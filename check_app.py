import json
import io
import tempfile
import time
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image, JpegImagePlugin
import engine
from release_info import VERSION
import inspection
import darkroom

def run(report):
    report=Path(report);result={'version':VERSION}
    try:
        start=time.perf_counter()
        assert engine.raw_core.library(True).jtl_unbalanced()==1
        core=engine.raw_core.library();result['libraw']={'version':core.jtl_version().decode(),'commit':core.jtl_commit().decode()}
        with tempfile.TemporaryDirectory(prefix='jtl-check-') as directory:
            directory=Path(directory);path=directory/'测试 image.png'
            yy,xx=np.mgrid[:385,:577];source=np.stack(((xx//3+yy//4)%256,(xx//2)%256,(yy//2)%256),axis=2).astype('uint8');Image.fromarray(source).save(path)
            grade=darkroom.Grade(ev=-18,brightness=7,contrast=11,saturation=13,vibrance=5,shoulder=17,curves=((0,156,820,1842,4000,6400,10000),*darkroom.NEUTRAL[1:]));photo=engine.load(path);model=engine.Engine();preview,controls=model.predict(photo,grade)
            inspected,actual,fields=model.preview_pass(photo,grade,True)
            assert np.array_equal(preview,inspected) and all(np.array_equal(left,right) for left,right in zip(controls,actual))
            assert np.allclose(fields['regions'].sum(axis=1),1,atol=1e-5)
            for idx in range(3):assert np.allclose(fields[f'routing_{idx}'].sum(axis=-1),1,atol=1e-5)
            adjusted=engine.display(engine.analysis_base(photo,grade)[photo.crop]);cache=(grade,inspected,actual,adjusted,fields)
            for mode,(_,variants,_) in inspection.MODES.items():
                for idx in range(max(1,len(variants))):
                    layer=inspection.draw_layer(photo,cache,mode,idx,(.2,.7));assert layer.dtype==np.uint8 and layer.shape==((16,16,3) if mode=='routing' else preview.shape)
            result['inspection_views']=len(inspection.MODES)
            scan=model.analyze_preview(photo,grade);assert len(inspection.MASK_CYCLE)==len(set(inspection.MASK_CYCLE))==23
            assert all(np.array_equal(old,new) for old,new in zip(controls,scan[2])) and all(np.array_equal(fields[key],scan[4][key]) for key in engine.SIGNALS)
            sizes=[]
            for edge in engine.PREVIEW_EDGES:
                frame,selected,view,original=model.render_preview(photo,scan,edge,lambda:False);assert selected==edge and view.shape==original.shape and max(view.shape[:2])==min(edge,577) and frame[1].shape==preview.shape
                sizes.append(max(view.shape[:2]))
            assert np.array_equal(original,engine.display(engine.prepare(engine.linear(source,False),grade,scene_referred=False)));result['preview_edges']=sizes;result['spatial_masks']=len(inspection.MASK_CYCLE)
            out=engine.export(model,photo,grade,controls,directory,lambda *counts:None,lambda:False,output='pair',jpeg_quality=100)
            with tifffile.TiffFile(out) as doc:
                data=doc.asarray();assert data.shape==source.shape and data.dtype==np.uint16 and 34675 in doc.pages[0].tags;icc=doc.pages[0].tags[34675].value
            assert np.ptp(data)>4096 and np.array_equal(np.asarray(Image.open(path)),source)
            with Image.open(out.with_suffix('.jpg')) as companion,io.BytesIO() as buffer:
                Image.fromarray(((data.astype('uint32')+128)//257).astype('uint8')).save(buffer,'JPEG',quality=100,subsampling=0);buffer.seek(0)
                with Image.open(buffer) as reference:assert companion.quantization==reference.quantization and np.array_equal(np.asarray(companion),np.asarray(reference))
                assert JpegImagePlugin.get_sampling(companion)==0 and companion.size==source.shape[1::-1] and companion.info['icc_profile']==icc
            lonely=out.with_name(out.stem+'-2.jpg');lonely.write_bytes(b'keep');repeat=engine.export(model,photo,grade,scan[2],directory,lambda *counts:None,lambda:False,output='pair')
            assert repeat.stem==out.stem+'-3' and not lonely.with_suffix('.tif').exists() and lonely.read_bytes()==b'keep' and np.array_equal(data,tifffile.imread(repeat))
            single=engine.export(model,photo,grade,controls,directory,lambda *_:None,lambda:False)
            assert single.suffix=='.jpg' and not single.with_suffix('.tif').exists()
            with Image.open(single) as im,io.BytesIO() as buffer:
                Image.new('RGB',(8,8)).save(buffer,'JPEG',quality=90,subsampling=0);buffer.seek(0)
                with Image.open(buffer) as reference:assert im.quantization==reference.quantization
                assert JpegImagePlugin.get_sampling(im)==0 and im.size==source.shape[1::-1] and im.info['icc_profile']
            result['default_export']='JPEG only, Q90 4:4:4 with ICC'
            before=set(directory.iterdir());stage=[]
            try:engine.export(model,photo,grade,controls,directory,lambda value,total:stage.append(value),lambda:bool(stage and stage[-1]>=97))
            except InterruptedError:pass
            else:raise AssertionError('Export did not cancel')
            assert before==set(directory.iterdir());result['export_pair']='16-bit TIFF and matching Q100 4:4:4 JPEG with ICC; collision and cancellation passed'
            ramp=np.linspace(0,4,4001,dtype='f')[:,None,None].repeat(3,axis=2)
            compressed=engine.prepare(ramp,darkroom.Grade(shoulder=100,chroma=0))[:,0,0]
            assert np.all(np.diff(compressed)>0) and .60<compressed[1000]<.62
            result['linear_white_at_full_compression']=float(compressed[1000])
            plain=model.analyze_preview(photo,darkroom.Grade(strength=0,grain=0))
            assert plain[2] is None and np.array_equal(plain[1],plain[3])
            gray=model.analyze_preview(photo,darkroom.Grade(saturation=-100))
            assert not np.ptp(gray[4]['proxy_codes'],axis=2).any()
            result['controls']='0% bypass, final desaturation, graded luminance knee'
            assert model.profile=='vivid' and out.name.endswith('-Leica-Vivid.tif') and fields['features_12'].shape[-2:]==(27,36)
            import edge_sampling
            import m9, m9_spectral as sp
            _,digest=sp.factory_ssf()
            _,body_digest=sp.m9_response()
            factory_photo=engine.load(path)
            context=m9.camera(factory_photo)
            m9_grade=darkroom.Grade(target='m9',grain=0)
            m9_scan=model.analyze_preview(factory_photo,m9_grade)
            assert m9_scan[4]['m9_only'].shape==m9_scan[1].shape
            if not (sp.ROOT/'m9-profiles'/'M9.csv').is_file():
                assert context.profiles['target']==body_digest
                reference=sp.OBS['targets'][1]
                np.testing.assert_allclose(context.response(np.ones((1,1,3),'f'))[0,0],
                                           reference/reference[1],atol=1e-6)
            result['m9']={'factory_sha256':digest,'body_sha256':body_digest,'active_sha256':context.profiles['target'],
                          'profile':context.label,'preview':list(m9_scan[1].shape)}
            other=m9.camera(factory_photo,'m10r')
            scan10=model.analyze_preview(factory_photo,darkroom.Grade(target='m10r',grain=0))
            assert len(context.samples)==3600 and len(other.samples)==24576
            assert scan10[1].shape==m9_scan[1].shape and np.any(scan10[1]!=m9_scan[1])
            import m10r
            _,digest10=m10r.response()
            if not (sp.ROOT/'m9-profiles'/'M10-R.csv').is_file():
                assert other.profiles['target']==digest10
            result['m10r']={'profile':other.label,'gain':other.auto,'kelvin':other.kelvin,
                'cm_sha256':m10r.CM_SHA256,'illuminants_K':m10r.temps.tolist(),
                'calibration':m10r.CALIBRATION,'meter_sha256':m10r.METER_SHA256,
                'prior_sha256':m10r.SSF_SHA,'body_sha256':digest10,
                'active_sha256':other.profiles['target']}
            result['profiles']=['vivid','m9','m10r']
            result['edge_sampling']='native' if edge_sampling.native() else 'reference'
            precision={};once=lambda *counts:None;never=lambda:False
            candidate,control=model,controls
            exact=np.empty(source.shape,'uint16');fast=np.empty_like(exact);speed=engine.FullSpeed()
            candidate.tiles(photo,grade,control,source,False,exact,once,never,tile=192)
            candidate.tiles(photo,grade,control,source,False,fast,once,never,tile=192,speed=speed)
            delta=np.abs(exact.astype('i')-fast.astype('i'))/257;mae=float(delta.mean());p999=float(np.quantile(delta,.999));assert mae<.05 and p999<.55,(candidate.profile,mae,p999)
            precision[candidate.profile]={'graphics':bool(speed.sessions or speed.compute),'device':speed.compute.name if speed.compute else None,'chroma_opencl':bool(speed.compute and speed.compute.filtered),'fallback':candidate.compute_error,'mean_error_u8':mae,'p999_error_u8':p999}
            result['full_export_precision']=precision
            from sensor import GRBG,demosaic
            from texture import chroma,grain_strips
            rng=np.random.default_rng(13);sensor=rng.uniform(.1,.8,(113,141)).astype('f')
            for row in range(2):
                for col in range(2):
                    pattern=np.roll(GRBG,(row,col),(0,1));small=demosaic(sensor,pattern,1,lambda:False,64);large=demosaic(sensor,pattern,1,lambda:False,256);assert small.shape==(113,141,3) and np.max(abs(small-large))<5e-5
                    speed=engine.FullSpeed();optimized=demosaic(sensor,pattern,1,never,64,speed=speed);assert np.max(abs(large-optimized))<.005
            result['bayer_graphics']=bool(speed.sessions)
            import highlights
            wb=np.array([2.25,1,1.875],'f');rows,cols=np.mgrid[:224,:288].astype('f');intensity=.075+4*np.maximum(0,1-((cols-139)/90)**2-((rows-113)/78)**2)
            camera=np.minimum(intensity[...,None]*np.array([1.02,.95,.72],'f'),wb);restored=highlights.recover(camera,wb,wb*65535,never)
            assert np.allclose(restored[113,139],[2.3078513,2.1494691,1.6290716],atol=4e-5);result['highlight_recovery']='RawTherapee 5.12, native camera RGB, Color Propagation, blur 0'
            gray=np.full((128,128,3),.35,'f');gray[:,:,0]+=rng.normal(0,.018,gray.shape[:2]);gray[:,:,2]+=rng.normal(0,.018,gray.shape[:2]);filtered=chroma(gray,70)
            assert (filtered[:,:,0]-filtered[:,:,2]).std()<(gray[:,:,0]-gray[:,:,2]).std()*.85 and np.max(np.abs((engine.encode(gray)-engine.encode(filtered))@engine.LUMA))<1e-5
            blank=np.full((145,160,3),28000,'uint16');grain=np.concatenate(tuple(grain_strips(blank,grade,800)));assert np.array_equal(grain,np.concatenate(tuple(grain_strips(blank,grade,800)))) and np.array_equal(grain[:,:,0],grain[:,:,1]) and grain.std()>0
            result['texture']='BayerNet four phases / tiling; chroma-only; M9 repeatability'
            photo=engine.load(out);assert photo.proxy.shape==(384,512,3)
            from dataclasses import asdict, replace
            from auto_exposure import luma
            matched=model.auto_exposure(photo)
            assert abs(matched.after-matched.target)<=abs(matched.before-matched.target)+1e-5
            selected=model.analyze_preview(photo,replace(darkroom.DEFAULT,ev=matched.ev))
            assert abs(luma(selected[4]['proxy_codes'])-matched.after)<1e-5
            result['auto_exposure']=asdict(matched)
            result.update(ok=True,output=list(source.shape[:2][::-1]),preview=list(preview.shape[:2][::-1]),seconds=round(time.perf_counter()-start,3))
    except Exception as exc:
        import traceback
        result.update(ok=False,error=str(exc),detail=traceback.format_exc())
    report.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');return 0 if result['ok'] else 1
