import hashlib
import json
import io
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import tempfile
from pathlib import Path
from dataclasses import dataclass, field

import cv2
import numpy as np
import onnxruntime as ort
import raw_core
import tifffile
from PIL import Image, ImageCms, ImageOps
import darkroom
import m9
import edge_sampling
import linear_dng
import adobe_input
import raw_profile
import adobe_highlights
import capture
from full_speed import FullSpeed
import sensor
import evidence_grid
import pipeline
import texture

ort.disable_telemetry_events()
ASSETS = Path(__file__).resolve().parent / 'assets'
RAW = set('dng arw nef nrw cr2 cr3 raf rw2 orf pef srw iiq 3fr erf'.split())
RASTER = set('jpg jpeg png tif tiff webp'.split())
LUMA = np.array([.2126, .7152, .0722], np.float32)
cv2.setNumThreads(min(4,os.cpu_count() or 1))

def encode(rgb):
    return np.where(rgb <= .0031308, 12.92*rgb, 1.055*np.maximum(rgb,0)**(1/2.4)-.055)

def decode(rgb):
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)

def display(rgb):
    return np.ascontiguousarray(np.rint(255*np.clip(encode(rgb),0,1)).astype('uint8'))

def codes16(linear_rgb):
    return np.rint(np.clip(encode(linear_rgb),0,1)*65535).astype(np.uint16)

def signature(path):
    stat=path.stat()
    return stat.st_size,stat.st_mtime_ns

def orientation(arr,value):
    return {2:lambda v:v[:,::-1],3:lambda v:v[::-1,::-1],4:lambda v:v[::-1],5:lambda v:v.swapaxes(0,1),6:lambda v:np.rot90(v,-1),7:lambda v:v.swapaxes(0,1)[::-1,::-1],8:lambda v:np.rot90(v,1)}.get(value,lambda v:v)(arr)

def profile16(rgb,profile):
    if not profile:return rgb
    from PySide6.QtGui import QImage,QColorSpace
    source=QColorSpace.fromIccProfile(profile)
    if not source.isValid():raise ValueError('无法识别这张照片的色彩配置。')
    dest=QColorSpace(QColorSpace.SRgb)
    if source==dest:return rgb
    rgba=np.empty((*rgb.shape[:2],4),dtype='uint16');rgba[:,:,:3]=rgb;rgba[:,:,3]=65535
    image=QImage(rgba.data,rgba.shape[1],rgba.shape[0],rgba.strides[0],QImage.Format_RGBA64);image.setColorSpace(source)
    result=image.convertedToColorSpace(dest,QImage.Format_RGBA64)
    if result.isNull():raise ValueError('无法转换这张照片的色彩配置。')
    return np.asarray(result.constBits()).view('uint16').reshape(rgba.shape)[:,:,:3].copy()

def cache_camera(image,cancelled):
    if image.nbytes<=48*1024**2:return image
    try:
        if shutil.disk_usage(tempfile.gettempdir()).free<image.nbytes+128*1024**2:return None
        with tempfile.TemporaryFile() as store:
            for top in range(0,len(image),128):
                if cancelled():raise InterruptedError('已取消')
                store.write(memoryview(image[top:top+128]).cast('B'))
            store.flush();return np.memmap(store,dtype='f',mode='r',shape=image.shape)
    except InterruptedError:raise
    except OSError:return None

def adobe_pixels(path,quick,cancelled,progress,info,quick_edge,retain_camera,spectral,*,mode=None):
    # Keep the native reader for developed exports and special LinearRaw files.
    if mode is None:mode=adobe_input.inspect(path)
    if mode=='other' or (mode not in ('direct','packed') and not adobe_input.converter().is_file()):
        return None
    if cancelled(): raise InterruptedError('已取消')
    if progress: progress(0,3)
    with tempfile.TemporaryDirectory(prefix='jtl-adobe-') as temp:
        src=adobe_input.linear(path,Path(temp))
        with tifffile.TiffFile(src) as doc:
            root,raw=adobe_input.main_image(doc)
            profile=raw_profile.resolve(path,src,root,raw)
            fixed=profile.fixed
            matrix=profile.matrix(spectral)
            image,*_=adobe_input.samples(root,raw)
    if cancelled(): raise InterruptedError('已取消')
    if progress: progress(1,3)
    if info is not None:
        peak=image.max(2)
        info.update(edge=max(image.shape[:2]),method='Linear RGB',
                    clipping=capture.loss(peak) if peak.max()>.970 else None,
                    decoder='Adobe Linear DNG',matrix_source=profile.source,matrix_detail=profile.detail)
        del peak
    image=adobe_highlights.recover(image,fixed,cancelled)
    if cancelled(): raise InterruptedError('已取消')
    if progress: progress(2,3)
    if info is not None and retain_camera:
        cached=cache_camera(image,cancelled)
        info['camera']=(cached,matrix) if cached is not None else None
    out=sensor.to_working(fit_edge(image,quick_edge) if quick else image,matrix,None,cancelled)
    if progress: progress(3,3)
    return out,True


def pixels(path,quick,cancelled=lambda:False,progress=None,info=None,quick_edge=640,speed=None,*,retain_camera=True,spectral=False):
    kind=path.suffix.lower().lstrip('.')
    native_profile=None
    if kind in RAW:
        mode=adobe_input.inspect(path)
        # Preserve Vivid's native BayerNet when an embedded calibration exists.
        # A library's built-in camera table is not evidence of a file profile.
        if mode=='raw' and not spectral and kind not in ('nef','nrw'):
            native_profile=raw_profile.original_profile(path)
        if native_profile is None or native_profile.display is None:
            converted=adobe_pixels(path,quick,cancelled,progress,info,quick_edge,retain_camera,spectral,mode=mode)
            if converted is not None: return converted
            if mode!='other':
                native_profile=raw_profile.original_profile(path)
    if kind == 'dng':
        decoded = linear_dng.read(path, quick_edge if quick else None, cancelled, progress, info=info,spectral=spectral)
        if decoded is not None:
            image, native_edge = decoded
            if info is not None:
                info.update(edge=native_edge, method='Linear RGB')
            return image, True
    if kind in RAW:
        import contextlib
        from jcam_jxl import read as jxl_read
        alternate=jxl_read(path,spectral=spectral) if kind=='dng' else None
        with (contextlib.nullcontext(alternate) if alternate is not None else raw_core.Reader(path,spectral=spectral)) as raw:
            if native_profile is not None and (spectral or native_profile.display is not None):
                if spectral:
                    raw.working_basis=linear_dng.fixed_matrix(native_profile.tags,baseline=False)
                else:
                    # BayerNet operates on balanced channels. Factor that same
                    # gain out of the transform instead of applying it twice.
                    matrix,wb=raw_profile.working_matrix(native_profile.tags)
                    raw.camera_whitebalance=[*wb,1.]
                    raw.color_matrix=matrix/wb[None,:]
                if info is not None:
                    info.update(matrix_source=native_profile.source,matrix_detail=native_profile.detail)
            def retain(image,matrix):
                info['edge']=max(image.shape[:2]);cached=cache_camera(image,cancelled);info['camera']=(cached,matrix) if cached is not None else None
            def retain_clipping(cells):info['clipping']=cells
            arr=sensor.read(raw,quick,cancelled,progress,quick_edge,speed,
                            retain if info is not None and retain_camera else None,
                            retain_clipping if info is not None else None,record=info,spectral=spectral);bayer=arr is not None
            if not bayer:
                unscaled=raw.process(quick and max(raw.sizes.height,raw.sizes.width)//2>=quick_edge)
                arr=(sensor.to_working(unscaled.astype('f')/65535,sensor.fixed_matrix(raw),None,cancelled,inplace=True)
                     if spectral else unscaled)
            if info is not None:info.setdefault('edge',max(raw.sizes.height,raw.sizes.width));info['method']='BayerNet' if bayer else 'LibRaw'
        return arr,True
    if kind not in RASTER:raise ValueError('请选择 JPEG、PNG、TIFF、WebP 或相机 RAW 文件。')
    if kind in ('tif','tiff'):
        with tifffile.TiffFile(path) as doc:
            page=doc.pages[0]
            if page.dtype==np.uint16 and page.photometric.name=='RGB' and page.samplesperpixel==3:
                try:arr=page.asarray()
                except ValueError:arr=None
                if arr is not None:
                    arr=np.moveaxis(arr,0,-1) if page.planarconfig==2 else arr
                    arr=profile16(arr,page.tags[34675].value if 34675 in page.tags else None)
                    return orientation(arr,int(page.tags[274].value) if 274 in page.tags else 1),False
    with Image.open(path) as opened:
        if info is not None:info['edge']=max(opened.size)
        if kind=='png':
            with path.open('rb') as stream:signature_bytes=stream.read(26)
            if len(signature_bytes)==26 and signature_bytes[24]==16:
                arr=cv2.imdecode(np.fromfile(path,dtype='uint8'),cv2.IMREAD_UNCHANGED)
                if arr is None:raise ValueError('无法解码这张 PNG。')
                if arr.ndim==2:arr=np.repeat(arr[:,:,None],3,axis=2)
                rgb=profile16(np.ascontiguousarray(arr[:,:,:3][:,:,::-1]),opened.info.get('icc_profile'))
                if arr.shape[2]==4:
                    alpha=arr[:,:,3:4].astype('f')/65535;rgb=np.rint(rgb*alpha+65535*(1-alpha)).astype('uint16')
                return orientation(rgb,opened.getexif().get(274,1)),False
        if quick and kind in ('jpg','jpeg'):opened.draft('RGB',(max(1024,quick_edge),)*2)
        prepared=ImageOps.exif_transpose(opened)
        if quick:prepared.thumbnail((max(1280,quick_edge),)*2,Image.Resampling.LANCZOS)
        profile=prepared.info.get('icc_profile')
        if 'A' in prepared.getbands() or 'transparency' in prepared.info:
            rgba=prepared.convert('RGBA'); background=Image.new('RGB',rgba.size,'white');background.paste(rgba,mask=rgba.getchannel('A'));prepared=background
        if profile:
            prepared=ImageCms.profileToProfile(prepared,ImageCms.ImageCmsProfile(io.BytesIO(profile)),ImageCms.createProfile('sRGB'),outputMode='RGB')
        return np.asarray(prepared.convert('RGB')),False

def linear(arr,already):
    if already and arr.dtype==np.float32:return arr
    rgb=arr.astype(np.float32)/np.iinfo(arr.dtype).max
    return rgb if already else decode(rgb)

@dataclass
class Photo:
    path: Path
    stamp: tuple
    proxy: np.ndarray
    crop: tuple
    iso:int=400
    full_scale:float=1.
    method:str='RGB'
    detail:tuple=None
    camera:tuple=None
    preview_master:np.ndarray=None
    clipping:np.ndarray=None
    proxy_clipping:np.ndarray=None
    monochrome:bool=False
    scene_referred:bool=False
    record:dict=field(default_factory=dict)
    identity:object=field(default_factory=object,repr=False)
    basic_cache:tuple=field(default=None,repr=False)

    # None for already-rendered RGB or synthetic input. A decoded RAW must
    # never be shared across the two incompatible radiometric conventions.
    spectral_raw:bool=None

    def require_input(self,grade):
        if self.spectral_raw is not None and grade.spectral!=self.spectral_raw:
            raise ValueError('当前 RAW 底图与显影模式不匹配，请重新读取。')


def load(path,cancelled=lambda:False,*,speed=None,retain_camera=True,spectral=False):
    path=Path(path);stamp=signature(path);info={};raw=path.suffix.lower().lstrip('.') in RAW
    if raw and speed is None:
        speed=FullSpeed()
    arr,already=pixels(path,True,cancelled,info=info,quick_edge=1600 if raw else 640,speed=speed,
                       retain_camera=retain_camera,spectral=spectral)
    height,width=arr.shape[:2];tw,th=(512,384) if width>=height else (384,512)
    scale=min(tw/width,th/height);sw,sh=max(1,round(width*scale)),max(1,round(height*scale))
    if max(width,height)>1600:
        scale=min(1,1600/max(width,height));arr=cv2.resize(arr,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_AREA)
    small=cv2.resize(linear(arr,already),(sw,sh),interpolation=cv2.INTER_AREA)
    left,top=(tw-sw)//2,(th-sh)//2
    image=cv2.copyMakeBorder(small,top,th-sh-top,left,tw-sw-left,cv2.BORDER_REPLICATE)
    if signature(path)!=stamp:raise ValueError('照片在读取时已改变，请重新打开。')
    calibrated=info.get('method') in ('BayerNet','Linear RGB') or (spectral and info.get('method')=='LibRaw')
    master=arr if calibrated else None
    cells=info.get('clipping');proxy_clipping=evidence_grid.preview_evidence(cells,(sw,sh))
    return Photo(path,stamp,image,(slice(top,top+sh),slice(left,left+sw)),texture.source_iso(path),info.get('edge',max(height,width))/max(sw,sh),info.get('method','RGB'),camera=info.get('camera'),preview_master=master,clipping=cells,proxy_clipping=proxy_clipping,monochrome=info.get('monochrome',False),
                 scene_referred=calibrated and not info.get('developed',False), spectral_raw=spectral if raw else None,
                 record={k:info[k] for k in ('calibration','loss_counts','developed','all_lost_cells','cell_count','network_gain','network_at_limit','observed_rgb','matrix_source','matrix_detail') if k in info})

def prepare(rgb,grade,speed=None,*,scene_referred=True):
    return pipeline.develop(rgb,pipeline.Basic.from_grade(grade),scene_referred,speed)


def analysis_scene(photo,grade):
    photo.require_input(grade)
    # 1.0.5 estimates its controls on the padded 512 proxy. Sampling first
    # matters: a nonlinear shoulder does not commute with area resampling.
    basic = pipeline.Basic.from_grade(grade)
    if photo.basic_cache is None or photo.basic_cache[0] != basic:
        frame = pipeline.prepare_scene(photo.proxy,basic,photo.scene_referred)
        photo.basic_cache = basic,frame
    return photo.basic_cache[1]


def analysis_base(photo,grade):
    return analysis_scene(photo,grade).display_range()[0]


PREVIEW_EDGES=(256,512,1024,1600)

def fit_edge(image,edge):
    height,width=image.shape[:2];scale=min(1.,edge/max(height,width))
    if scale==1.:return image
    return cv2.resize(image,(max(1,round(width*scale)),max(1,round(height*scale))),interpolation=cv2.INTER_AREA)

def preview_input(photo,edge,cancelled):
    if edge not in PREVIEW_EDGES:raise ValueError('无效的预览分辨率。')
    if signature(photo.path)!=photo.stamp:raise ValueError('原文件已改变，请重新打开。')
    base=photo.proxy[photo.crop];native_edge=round(photo.full_scale*max(base.shape[:2]));edge=min(edge,native_edge)
    if native_edge>=max(base.shape[:2]) and edge<=max(base.shape[:2]):return fit_edge(base,edge)
    if photo.detail is not None and photo.detail[0]==edge:return photo.detail[1]
    if photo.preview_master is not None:return fit_edge(photo.preview_master,edge)
    image,already=pixels(photo.path,True,cancelled,quick_edge=edge,spectral=bool(photo.spectral_raw))
    if cancelled():raise InterruptedError('已取消')
    detail=np.ascontiguousarray(linear(fit_edge(image,edge),already))
    if signature(photo.path)!=photo.stamp:raise ValueError('原文件已改变，请重新打开。')
    photo.detail=(edge,detail);return detail

def nchw(arr):return np.ascontiguousarray(arr.transpose(2,0,1)[None],dtype=np.float32)

def hwc(arr):return np.ascontiguousarray(arr[0].transpose(1,2,0))

DEFAULT_PROFILE='vivid'
SIGNALS=['regions',*(f'features_{depth}' for depth in (3,6,9,12)),*(f'routing_{idx}' for idx in range(3))]

class AtlasRetryOnCPU(Exception):
    pass


class Engine:
    preview_16bit = False

    def __init__(self,profile=DEFAULT_PROFILE):
        if profile!=DEFAULT_PROFILE:raise ValueError(profile)
        self.profile=profile
        self.folder=ASSETS/'vivid'
        self.sessions={}
        self.atlas=self.folder/'atlas.onnx'
        manifest=json.loads((self.folder/'model.json').read_bytes())
        self.atlas_ready=(self.atlas.is_file() and hashlib.sha256(
            self.atlas.read_bytes()).hexdigest()==manifest['edge_sampling']['atlas.onnx'])
        self._analysis_cache=None
        self._detail_cache=None
        self.compute=None
        self.compute_error=None
        self.interactive=FullSpeed()

    def accelerator(self,speed):
        if not (speed and speed.opencl and self.atlas_ready) or self.compute_error is not None:
            return None
        if self.compute is None:
            try:
                from gpu_vivid import Backend
                self.compute=Backend(self.atlas)
            except (ImportError,RuntimeError,OSError,ValueError,AttributeError,MemoryError) as exc:
                self.compute_error=str(exc)
                return None
        speed.compute=self.compute
        return self.compute

    def disable_compute(self,speed,reason):
        self.compute_error=speed.failure=str(reason)
        self.compute=speed.compute=self.interactive.compute=None

    def session(self,key,*,controls_only=False):
        if controls_only and (self.folder/(key+"_control.onnx")).is_file():
            key+="_control"
        if key not in self.sessions:
            if key.startswith(('portrait','landscape')):
                for other in ('portrait','landscape','portrait_control','landscape_control'):
                    self.sessions.pop(other,None)
            opts=ort.SessionOptions();opts.intra_op_num_threads=min(4,os.cpu_count() or 1);opts.inter_op_num_threads=1
            opts.add_session_config_entry('session.intra_op.allow_spinning','0')
            path=self.folder/(key+'.onnx')
            if key.startswith(('portrait','landscape')):
                if key.endswith('_control'):
                    opts.intra_op_num_threads=min(6,os.cpu_count() or 1)
                meta=json.loads((self.folder/'model.json').read_text(encoding='utf8'))
                if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['metering' if key.endswith('_control') else 'four_phase'][path.name]:
                    raise ValueError('徕卡生动模型版本不匹配，请重新安装或运行 tools/prepare_vivid.py。')
            self.sessions[key]=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
        return self.sessions[key]

    def predict(self,photo,grade):
        view,controls,_ = self.preview_pass(photo,grade,False)
        return view,controls

    def preview_pass(self,photo,grade,inspect,rgb=None):
        scan=self.analyze_preview(photo,grade,rgb=rgb)
        return (texture.preview_codes(scan[4]['proxy_codes'],grade,photo.iso,photo.full_scale),
                scan[2],scan[4] if inspect else None)

    def apply_look(self,photo,grade,codes,image,already,cancelled):
        """Optional adaptive candidate. Never runs after the manual controls."""

    def export_controls(self,photo,grade):
        return self._analysis(photo,grade,None)[2]

    def look_status(self,photo,grade):
        if grade.spectral and photo and grade.target in photo.record:
            ctx=photo.record[grade.target]
            return ctx.label+('' if grade.strength else ' · 无重打光')
        return '基础显影 · 风格已关闭' if not grade.strength else ''

    def check_export_source(self, photo, grade):
        photo.require_input(grade)
        if signature(photo.path) != photo.stamp:
            raise ValueError('原文件已改变，请重新打开后再导出。')

    def _analysis(self,photo,grade,options,rgb=None):
        """Cache by upstream inputs only. Each Engine owns one model profile."""
        def cancelled():return options is not None and options.terminate
        edge_sampling.check(cancelled)
        photo.require_input(grade)
        key=(photo.identity, self.profile, pipeline.Basic.from_grade(grade))
        if rgb is None and self._analysis_cache is not None and self._analysis_cache[0]==key:
            return self._analysis_cache[1] if grade.strength else (
                self._analysis_cache[1][0],None,None,{})
        frame = analysis_scene(photo,grade) if rgb is None else pipeline.Scene(np.clip(rgb,0,1),0.)
        source = frame.crop(photo.crop)
        if not grade.strength:
            return source,None,None,{}
        controls,signals=self._controls(frame,options)
        result=self._render_analysis(photo,source,controls,signals,options)
        if rgb is None:
            self._analysis_cache=(key,result)
        return result

    def _controls(self,frame,options):
        bounded = frame.model_input()
        direction='landscape' if bounded.shape[1]==512 else 'portrait'
        # Cache the four-phase controls. Render the small preview through the
        # same edge-aware tile path as the detailed view and the final file.
        names=['fine','prior','grid1','grid2']+SIGNALS
        fine,prior,g1,g2,*features=self.session(direction,controls_only=True).run(
            names,{'linear_rgb':nchw(bounded)},options)
        controls=(hwc(fine),hwc(prior),g1,g2)
        return controls,dict(zip(SIGNALS,features))

    def _render_analysis(self,photo,source,controls,signals,options):
        def cancelled():return options is not None and options.terminate
        candidate=np.empty(source.rgb.shape,'uint16')
        self._candidate(photo,controls,source,candidate,lambda *_:None,cancelled,384,options,self.interactive if options is not None else None,None)
        return source,candidate,controls,signals

    def auto_exposure(self,photo,options=None,grade=darkroom.DEFAULT):
        from auto_exposure import match
        return match(self,photo,options if options is not None else ort.RunOptions(),grade)

    def _compose(self,photo,grade,frame,candidate,dest,missing,cancelled,*,inspect=False):
        photo.require_input(grade)
        automatic_codes=np.empty_like(dest) if inspect else None
        if grade.strength and type(self).apply_look is not Engine.apply_look:
            if candidate is not dest:
                candidate=candidate.copy()
            self.apply_look(photo,grade,candidate,frame.display_range()[0],True,cancelled)
        context=m9.camera(photo,grade.target) if grade.spectral else None
        curve=m9.global_tone(frame,candidate,missing) if context and grade.strength else None
        passthrough = (not grade.spectral and grade.strength==100 and not photo.monochrome and
                       not (grade.brightness or grade.contrast or grade.vibrance or grade.saturation)
                       and grade.curves==darkroom.NEUTRAL)
        for y in range(0,len(frame.rgb),128):
            edge_sampling.check(cancelled)
            rows=slice(y,y+128)
            part=frame.crop(rows)
            # On the linear interval the default mix is exactly the encoded
            # candidate. Never skip highlight transfer or missing-channel handling.
            if passthrough:
                if candidate is not dest:
                    dest[rows]=candidate[rows]
                mask=None
                if part.bend and part.rgb.max()>np.float32(1-part.bend):
                    mask=pipeline.rgb_max(part.rgb)>np.float32(1-part.bend)
                if missing is not None and missing[rows].any():
                    lost=missing[rows]!=0
                    mask=lost if mask is None else mask|lost
                if mask is not None:
                    # A brighter automatic EV can put a few highlights in
                    # every strip. Recompose only those and missing channels.
                    pixels=pipeline.Scene(part.rgb[mask][:,None],part.bend)
                    base,transfer=pixels.display_range()
                    prediction=decode(candidate[rows][mask][:,None].astype('f')/65535)
                    weights=None if missing is None else missing[rows][mask][:,None]
                    look=pipeline.automatic(base,prediction,100,weights,False,transfer=transfer)
                    dest[rows][mask]=codes16(look[:,0])
                if inspect:
                    automatic_codes[rows]=dest[rows]
                continue
            base,transfer=part.display_range()
            prediction=decode(candidate[rows].astype('f')/65535) if grade.strength else None
            weights=None if missing is None else missing[rows]
            if context:
                look=m9.compose(context,grade,part.rgb,base,prediction,curve,weights,transfer)
            else:
                look=pipeline.automatic(base,prediction,grade.strength,weights,photo.monochrome,transfer=transfer)
            if inspect:
                automatic_codes[rows]=codes16(look)
            dest[rows]=codes16(pipeline.manual(look,grade,photo.monochrome))
        return automatic_codes

    def analyze_preview(self,photo,grade,options=None,*,rgb=None):
        def cancelled():return options is not None and options.terminate
        base,candidate,controls,signals=self._analysis(photo,grade,options,rgb)
        codes=np.empty(base.rgb.shape,'uint16')
        look=self._compose(photo,grade,base,candidate,codes,photo.proxy_clipping,cancelled,inspect=True)
        if grade.spectral:
            from dataclasses import replace
            signals=dict(signals)
            alone=np.empty_like(codes)
            self._compose(photo,replace(grade,strength=0),base,None,alone,photo.proxy_clipping,cancelled)
            signals['m9_only']=np.rint(alone/np.float32(257)).astype('uint8')
        small=np.rint(codes/np.float32(257)).astype('uint8')
        fields=dict(signals,proxy_codes=codes,auto_codes=look,clean=small)
        return grade,small,controls,display(base.display_range()[0]),fields

    def render_preview(self,photo,scan,edge,cancelled,options=None):
        edge_sampling.check(cancelled)
        grade,_,controls,source,fields=scan
        photo.require_input(grade)
        image=preview_input(photo,edge,cancelled)
        height,width=image.shape[:2]
        base_size=source.shape[1::-1]
        native_edge=photo.full_scale*max(base_size)
        if native_edge>=max(base_size) and edge<=max(base_size):
            codes=fit_edge(fields['proxy_codes'],edge)
            comparison=fit_edge(source,edge)
        else:
            key=(photo.identity,self.profile,pipeline.Basic.from_grade(grade),edge,bool(grade.strength))
            if self._detail_cache is None or self._detail_cache[0]!=key:
                speed=self.interactive if options is not None else None
                self.accelerator(speed)
                try:
                    base=pipeline.prepare_scene(image,pipeline.Basic.from_grade(grade),photo.scene_referred,speed)
                except texture.ChromaRetry:
                    self.disable_compute(speed,speed.failure)
                    base=pipeline.prepare_scene(image,pipeline.Basic.from_grade(grade),photo.scene_referred)
                candidate=np.empty(base.rgb.shape,'uint16') if grade.strength else None
                if candidate is not None:
                    self._candidate(photo,controls,base,candidate,lambda *counts:None,
                                    cancelled,384,options,self.interactive if options is not None else None,None)
                self._detail_cache=key,base,candidate
            _,base,candidate=self._detail_cache
            comparison=display(base.display_range()[0])
            evidence=evidence_grid.preview_evidence(photo.clipping,(width,height))
            codes=np.empty(base.rgb.shape,'uint16')
            self._compose(photo,grade,base,candidate,codes,evidence,cancelled)
        edge_sampling.check(cancelled)
        method=cv2.INTER_AREA if max(height,width)>=max(base_size) else cv2.INTER_LINEAR
        clean=cv2.resize(codes,base_size,interpolation=method)
        view=texture.preview_codes(codes,grade,photo.iso,native_edge/max(height,width),high_precision=self.preview_16bit)
        small=cv2.resize(view,base_size,interpolation=method)
        if self.preview_16bit:small=np.rint(small/257.).astype('uint8')
        return (grade,small,controls,source,dict(fields,clean=np.rint(clean/257.).astype('uint8'))),edge,view,comparison

    def tiles(self,photo,grade,controls,image,already,dest,progress,cancelled,tile=384,options=None,speed=None,scratch=None):
        # Radius four for the separable joint chroma filter.
        h,w=image.shape[:2]
        with tempfile.TemporaryFile(dir=scratch) as spool:
            basic=pipeline.Basic.from_grade(grade)
            pixels=np.memmap(spool,dtype='f',mode='w+',shape=image.shape)
            base=pipeline.Scene(pixels,pipeline.shoulder_width(basic,photo.scene_referred))
            try:
                if grade.chroma or grade.strength:
                    self.accelerator(speed)
                def prepare():
                    for y in range(0,h,192):
                        edge_sampling.check(cancelled)
                        bottom=min(y+192,h)
                        lo,hi=max(0,y-4),min(h,bottom+4)
                        strip=pipeline.prepare_scene(linear(image[lo:hi],already),basic,photo.scene_referred,speed).rgb
                        pixels[y:bottom]=strip[y-lo:bottom-lo]
                        progress(bottom,5*h)
                try:
                    prepare()
                except texture.ChromaRetry:
                    self.disable_compute(speed,speed.failure)
                    prepare()
                if grade.strength:
                    if controls is None:
                        controls=self.export_controls(photo,grade)
                    self._candidate(photo,controls,base,dest,lambda n,d:progress(20*d+73*n,100*d),
                                    cancelled,tile,options,speed,scratch)
                evidence=photo.clipping
                if evidence is not None and evidence.shape!=(h,w):
                    evidence=evidence_grid.preview_evidence(evidence,(w,h))
                self._compose(photo,grade,base,dest,dest,evidence,cancelled)
                progress(1,1)
            finally:
                pixels._mmap.close()

    def _candidate(self,photo,controls,frame,dest,progress,cancelled,tile,options,speed,scratch):
        ys,xs=photo.crop
        size=(xs.stop-xs.start,ys.stop-ys.start)
        grid=edge_sampling.moments(frame,size,encode,cancelled)
        gpu=self.accelerator(speed)
        if gpu is not None:
            try:
                with gpu.lock:
                    gpu.setup(controls,grid)
                    self._render_tiles(photo,controls,frame,dest,progress,cancelled,tile,options,speed,grid,gpu)
                return
            except InterruptedError:
                raise
            except (RuntimeError,OSError,ValueError,MemoryError) as exc:
                self.disable_compute(speed,exc)
                # Redraw the whole candidate, including any completed GPU tiles.
        try:
            self._render_tiles(photo,controls,frame,dest,progress,cancelled,tile,options,speed,grid)
        except AtlasRetryOnCPU:
            self._render_tiles(photo,controls,frame,dest,progress,cancelled,tile,options,None,grid)

    def _render_tiles(self,photo,controls,frame,dest,progress,cancelled,tile,options,speed,grid,gpu=None):
        image = frame.rgb
        fine,prior,grid1,grid2=controls
        height,width=image.shape[:2];ph,pw=photo.proxy.shape[:2];ys,xs=photo.crop
        sx=(xs.stop-xs.start)/width;sy=(ys.stop-ys.start)/height
        xmin=-round(xs.start/sx);ymin=-round(ys.start/sy)
        xmax=width+round((pw-xs.stop)/sx);ymax=height+round((ph-ys.stop)/sy)
        total=((width+tile-1)//tile)*((height+tile-1)//tile);count=0
        # Vivid has two serial four-layer 3x3 guides. Its maximum input
        # dependency radius is 8 pixels, independent of output dimensions.
        halo=8
        atlas=self.atlas
        maps=None
        if gpu is None and speed and self.atlas_ready and speed.available(atlas):
            maps=dict(fine_grid=nchw(fine),prior_grid=nchw(prior))
        cpu = None if maps or gpu else self.session('tile')
        def prepare_tile(top,left):
            bottom,right=min(height,top+tile),min(width,left+tile)
            first=max(xmin,left-halo);last=min(xmax,right+halo);upper=max(ymin,top-halo);lower=min(ymax,bottom+halo)
            xx=np.arange(first,last,dtype=np.int32);yy=np.arange(upper,lower,dtype=np.int32)
            sample=image[upper:lower,first:last] if 0<=first and last<=width and 0<=upper and lower<=height else image[yy.clip(0,height-1)[:,None],xx.clip(0,width-1)[None,:]]
            source=pipeline.Scene(sample,frame.bend).model_input()
            if gpu:
                region=(slice(top-upper,bottom-upper),slice(left-first,right-first))
                return (source,xx,yy),region,(slice(top,bottom),slice(left,right))
            px=(xs.start+(xx.astype('f')+.5)*sx)/pw;py=(ys.start+(yy.astype('f')+.5)*sy)/ph
            pos=np.empty((1,len(yy),len(xx),2),dtype='f');pos[0,:,:,0]=2*(px-.5*sx/pw)-1;pos[0,:,:,1]=(2*(py-.5*sy/ph)-1)[:,None]
            # Displace only the shared coefficient coordinates. The network's
            # RGB input and the display/highlight composition stay in place.
            delta=edge_sampling.displacement(source,grid,xx,yy,width,height,encode,cancelled)
            pos[0,:,:,0]+=delta[:,:,0]*np.float32(2/pw)
            pos[0,:,:,1]+=delta[:,:,1]*np.float32(2/ph)
            uv=(pos+1)*.5
            uv[0,:,:,0]+=.5*sx/pw
            uv[0,:,:,1]+=.5*sy/ph
            shared=dict(grid1=grid1,grid2=grid2,position=pos)
            if maps:
                shared.update(maps,guide_uv=uv*2-1)
            else:
                shared.update(fine=edge_sampling.sample(fine,uv[0]),
                              prior=edge_sampling.sample(prior,uv[0]))
            region=(slice(top-upper,bottom-upper),slice(left-first,right-first))
            return dict(shared,source=nchw(source)),region,(slice(top,bottom),slice(left,right))

        def render(prepared):
            args,region,output=prepared
            if gpu:
                result=gpu.render(*args,(width,height),photo.crop,(ph,pw))
                dest[output]=result[region]
                return
            if maps:
                result=speed.run(atlas,args)
                if result is None:
                    raise AtlasRetryOnCPU
            else:
                result=cpu.run(None,args,options)[0]
            central=result[0].transpose(1,2,0)[region]
            dest[output]=codes16(central)

        coords=((y,x) for y in range(0,height,tile) for x in range(0,width,tile))
        # Prepare a bounded number of tiles ahead of the GPU. DirectML sessions
        # must run serially. Pure CPU workers can finish their own tiles.
        workers=cpu_workers(total,tile) if options is None and not gpu else 1
        def process(top,left):
            prepared=prepare_tile(top,left)
            if maps:
                return prepared
            render(prepared)

        def finish(task):
            nonlocal count
            prepared=task.result()
            edge_sampling.check(cancelled)
            if maps:
                render(prepared)
            count+=1
            progress(count,total)

        if workers==1:
            for top,left in coords:
                edge_sampling.check(cancelled)
                render(prepare_tile(top,left))
                count+=1
                progress(count,total)
            return
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='jtl-render') as pool:
            pending=[]
            for top,left in coords:
                edge_sampling.check(cancelled)
                pending.append(pool.submit(process,top,left))
                if len(pending)>workers:
                    finish(pending.pop(0))
            for task in pending:
                finish(task)


def cpu_workers(total,tile):
    if total<6 or tile>384:
        return 1
    cores=os.cpu_count() or 1
    return 3 if cores>=16 else 2 if cores>=8 else 1


def render_full(engine,photo,grade,controls,target,progress,cancelled):
    engine.check_export_source(photo, grade)
    if cancelled():raise InterruptedError('已取消')
    raw=photo.path.suffix.lower().lstrip('.') in RAW;front=45 if raw else 0;finish=92 if grade.grain else 95
    speed=FullSpeed()
    if photo.camera is None:image,already=pixels(photo.path,False,cancelled,lambda done,total:progress(round(front*done/total),100),speed=speed,spectral=grade.spectral)
    else:image=sensor.to_working(*photo.camera,None,cancelled);already=True;front=0
    height,width=image.shape[:2];speed.sessions.clear()
    profile=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    dest=tifffile.memmap(target,shape=(height,width,3),dtype='uint16',photometric='rgb',metadata=None,extratags=[(34675,7,len(profile),profile,False)])
    try:
        engine.tiles(photo,grade,controls,image,already,dest,lambda done,total:progress(front+round((finish-front)*done/total),100),cancelled,speed=speed,scratch=target.parent)
        del image
        if grade.grain:
            top=0
            for strip in texture.grain_strips(dest,grade,photo.iso):
                if cancelled():raise InterruptedError('已取消')
                dest[top:top+len(strip)]=strip;top+=len(strip);progress(finish+round((95-finish)*top/height),100)
        dest.flush()
    finally:
        dest._mmap.close()
    if cancelled():raise InterruptedError('已取消')
    engine.check_export_source(photo, grade)
    return profile


@dataclass
class ExportPreview:
    view: np.ndarray
    tiff: Path
    profile: bytes
    scratch: tempfile.TemporaryDirectory
    key: tuple

    def close(self):
        self.scratch.cleanup()


def export_preview(engine,photo,grade,controls,edge,directory,progress,cancelled):
    """Keep the native TIFF available while its display-sized proof is open."""
    if edge not in PREVIEW_EDGES:raise ValueError('无效的预览分辨率。')
    scratch = tempfile.TemporaryDirectory(prefix='.jtl-', dir=directory)
    try:
        target = Path(scratch.name) / 'render.tif'
        profile = render_full(engine,photo,grade,controls,target,progress,cancelled)
        dest=tifffile.memmap(target,mode='r')
        try:
            result=fit_edge(dest,edge)
            if result is dest:result=dest.copy()
        finally:
            dest._mmap.close()
        if cancelled():raise InterruptedError('已取消')
        engine.check_export_source(photo, grade)
        progress(100,100)
        return ExportPreview(result, target, profile, scratch,(photo.identity,engine.profile,grade))
    except BaseException:
        scratch.cleanup()
        raise


DEFAULT_JPEG_QUALITY = 90
EXPORT_FORMATS = {'jpeg':'JPEG', 'tiff':'16 位 TIFF', 'pair':'TIFF + JPEG'}


def export(engine,photo,grade,controls,directory,progress,cancelled,*,preview=None,
           output='jpeg',jpeg_quality=DEFAULT_JPEG_QUALITY):
    if output not in EXPORT_FORMATS:
        raise ValueError('请选择 JPEG、TIFF 或 TIFF + JPEG。')
    write_tiff = output != 'jpeg'
    write_jpeg = output != 'tiff'
    if write_jpeg and (type(jpeg_quality) is not int or not 1 <= jpeg_quality <= 100):
        raise ValueError('JPEG 质量应为 1 到 100 之间的整数。')
    with tempfile.TemporaryDirectory(prefix='.jtl-',dir=directory) as scratch:
        temp=Path(scratch)/'render.tif';jpeg=temp.with_suffix('.jpg')
        if preview is None:
            profile=render_full(engine,photo,grade,controls,temp,progress,cancelled)
        else:
            engine.check_export_source(photo, grade)
            if preview.key!=(photo.identity,engine.profile,grade):
                raise ValueError('校样与当前照片或参数不匹配。')
            if write_tiff:
                with preview.tiff.open('rb') as source, temp.open('wb') as destination:
                    for block in iter(lambda: source.read(4 * 1024**2), b''):
                        if cancelled():raise InterruptedError('已取消')
                        destination.write(block)
            profile = preview.profile
        if write_jpeg:
            # A proof remains owned by the caller. Read it in place for JPEG-only saves.
            dest=tifffile.memmap(preview.tiff if preview is not None else temp,mode='r')
            try:
                height,width=dest.shape[:2]
                with Image.new('RGB',(width,height)) as companion:
                    for top in range(0,height,128):
                        if cancelled():raise InterruptedError('已取消')
                        band=((dest[top:top+128].astype('uint32')+128)//257).astype('uint8')
                        companion.paste(Image.fromarray(band),(0,top))
                    progress(97,100)
                    if cancelled():raise InterruptedError('已取消')
                    companion.save(jpeg,'JPEG',quality=jpeg_quality,subsampling=0,icc_profile=profile)
            finally:
                dest._mmap.close()
        if cancelled():raise InterruptedError('已取消')
        engine.check_export_source(photo, grade)
        for index in range(1,10001):
            suffix='' if index==1 else f'-{index}'
            target=Path(directory)/(photo.path.stem+'-Leica-'+({'m9':'M9','m10r':'M10-R'}.get(grade.target,engine.profile.title()))+suffix+'.tif')
            outputs=[]
            if write_tiff:outputs.append((temp,target))
            if write_jpeg:outputs.append((jpeg,target.with_suffix('.jpg')))
            reserved=[]
            try:
                for _,name in outputs:
                    try:handle=os.open(name,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
                    except FileExistsError:break
                    reserved.append(name);os.close(handle)
                if len(reserved)!=len(outputs):continue
                if cancelled():raise InterruptedError('已取消')
                for staged,name in outputs:os.replace(staged,name)
                reserved.clear();progress(100,100);return outputs[0][1]
            finally:
                for name in reserved:name.unlink(missing_ok=True)
        raise OSError('输出目录中同名成片太多，请选择其他目录。')
