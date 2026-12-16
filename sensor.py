import os
import struct
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import tifffile
import capture

SRGB_XYZ=np.array([[.4124564,.3575761,.1804375],[.2126729,.7151522,.0721750],[.0193339,.1191920,.9503041]])
GRBG=np.array([[1,0],[2,1]])

# Rawler v0.8.0, rawler/data/cameras/panasonic/dc-l10.toml (D65).
DC_L10_XYZ_TO_CAMERA = np.array([[.8056, -.3376, -.0782],
                                [-.4528, 1.2406, .2376],
                                [-.0790, .2517, .5688]])

def determinant3(matrix):
    # 3x3 determinant/inverse without LAPACK: np.linalg.det/inv reach OpenBLAS's
    # parallel dgetrf, whose stack probe exceeds the 512 KB stack of a Qt pool
    # thread and faults (SIGBUS) while a RAW is being opened.
    (a,b,c),(d,e,f),(g,h,i)=matrix
    return a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)

def inverse3(matrix):
    (a,b,c),(d,e,f),(g,h,i)=matrix
    det=a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)
    if not np.isfinite(det) or abs(det)<1e-12:raise ValueError('矩阵不可逆。')
    return np.array([[e*i-f*h,c*h-b*i,b*f-c*e],[f*g-d*i,a*i-c*g,c*d-a*f],[d*h-e*g,b*g-a*h,a*e-b*d]],'d')/det

@lru_cache(maxsize=1)
def network():
    options=ort.SessionOptions();options.intra_op_num_threads=min(8,os.cpu_count() or 1);options.inter_op_num_threads=1;options.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(Path(__file__).resolve().parent/'assets/bayer.onnx'),options,providers=['CPUExecutionProvider'])

def demosaic(plane,pattern,gain,cancelled,core=384,progress=None,speed=None):
    height,width=plane.shape;halo=36 if speed else 48
    dy,dx=next((row,col) for row in range(2) for col in range(2) if np.array_equal(np.roll(pattern,(row,col),(0,1)),GRBG))
    canonical=np.pad(plane,((dy,dy+height%2),(dx,dx+width%2)),mode='reflect')
    padded=np.pad(canonical,halo,mode='reflect');del canonical
    model_path=Path(__file__).resolve().parent/'assets/bayer.onnx'
    rows,cols=np.subtract(padded.shape,2*halo);image=np.empty((rows,cols,3),'f');count=0;total=((rows+core-1)//core)*((cols+core-1)//core)
    for top in range(0,rows,core):
        for left in range(0,cols,core):
            if cancelled():raise InterruptedError('已取消')
            block=padded[top:min(top+core,rows)+2*halo,left:min(left+core,cols)+2*halo];hh,ww=block.shape
            shape=(core+2*halo,core+2*halo) if speed and speed.apple and speed.available(model_path) else (hh,ww);sparse=np.zeros((1,3,*shape),'f')
            for row in range(2):
                for col in range(2):sparse[0,GRBG[row,col],row:hh:2,col:ww:2]=block[row::2,col::2]
            inputs={'mosaic':sparse};result=speed.run(model_path,inputs) if speed else None
            if result is None:result=network().run(None,inputs)[0]
            result=result[0,:,halo:hh-halo,halo:ww-halo].transpose(1,2,0)
            rgb=np.maximum(result,0)**2.2*gain;image[top:top+rgb.shape[0],left:left+rgb.shape[1]]=rgb;count+=1
            if progress:progress(count,total)
    return image[dy:dy+height,dx:dx+width]

def camera_mosaic(plane,pat,colors,black,white,wb,gain,cancelled):
    result=np.empty(plane.shape,'f');observed=np.zeros(3,'f')
    for row,col in np.ndindex(2,2):
        if cancelled():raise InterruptedError('已取消')
        index=pat[row,col];color=colors[row,col];site=plane[row::2,col::2];dest=result[row::2,col::2];span=white[index]-black[index]
        if not np.isfinite(span) or span<=0:raise ValueError('无效的 RAW 黑白电平。')
        observed[color]=max(observed[color],(float(site.max())-black[index])/span*wb[color]*65535)
        np.subtract(site,black[index],out=dest,dtype='f');dest*=wb[index]/(span*gain)
    np.maximum(result,0,out=result);np.power(result,1/2.2,out=result);np.minimum(result,1,out=result)
    return result,observed

def read_shading(path, shape):
    if path is None or Path(path).suffix.lower() != '.dng':
        return {}
    with tifffile.TiffFile(path) as dng:
        pages = list(dng.pages)
        for page in pages:
            if page.shape == shape and page.photometric == 32803:
                tag = page.tags.get(51009)
                return parse_shading(tag.value, shape) if tag is not None else {}
            if page.pages is not None:
                pages.extend(page.pages)
    return {}


def parse_shading(data, shape):
    if not isinstance(data, bytes) or len(data) < 4:
        return {}
    maps = {}
    count, = struct.unpack_from('>I', data)
    offset = 4
    for _ in range(count):
        if offset + 16 > len(data):
            return {}
        opcode, _, _, length = struct.unpack_from('>4I', data, offset)
        offset += 16
        if offset + length > len(data):
            return {}
        if opcode == 9:
            if length < 76:
                return {}
            top, left, bottom, right, plane, planes, rp, cp, h, w, sy, sx, oy, ox, channels = struct.unpack_from('>10I4dI', data, offset)
            phase = (top, left)
            if (top > 1 or left > 1 or (bottom, right) != tuple(shape) or phase in maps
                    or (plane, planes, rp, cp, channels) != (0, 1, 2, 2, 1)
                    or not (1 <= h <= 256 and 1 <= w <= 256 and length == 76 + 4*h*w)
                    or not np.isfinite([sy, sx, oy, ox]).all() or min(sy, sx) <= 0):
                return {}
            grid = np.frombuffer(data, '>f4', h*w, offset + 76).astype('f').reshape(h, w)
            if not np.all(np.isfinite(grid) & (grid > 0) & (grid <= 64)):
                return {}
            maps[phase] = (grid, sy, sx, oy, ox)
        offset += length
    return maps if len(maps) == 4 and offset == len(data) else {}


def shading_columns(maps, colors, full_width, left, width):
    x = (np.arange(left, left+width, dtype='d') + .5) / full_width
    phases = []
    for (row, col), (grid, sy, sx, oy, ox) in maps.items():
        gx = np.clip((x - ox) / sx, 0, grid.shape[1] - 1)
        ix = gx.astype('i')
        a, b = grid[:, ix], grid[:, np.minimum(ix + 1, grid.shape[1] - 1)]
        horizontal = a + (b-a) * (gx-ix).astype('f')
        phases.append((colors[row, col], horizontal, sy, oy))
    return phases


def shade_rows(image, columns, full_height, top, cancelled):
    y = (np.arange(top, top+len(image), dtype='d') + .5) / full_height
    phases = []
    for color, horizontal, sy, oy in columns:
        gy = np.clip((y - oy) / sy, 0, len(horizontal) - 1)
        iy = gy.astype('i')
        phases.append((color, horizontal, iy, (gy-iy).astype('f')))
    for first in range(0, len(image), 128):
        if cancelled():
            raise InterruptedError('已取消')
        rows = image[first:first+128]
        gains = np.zeros_like(rows)
        for color, horizontal, iy, fraction in phases:
            slab = slice(first, first+len(rows))
            idx = iy[slab]
            a, b = horizontal[idx], horizontal[np.minimum(idx + 1, len(horizontal)-1)]
            gains[..., color] += (.5 if color == 1 else 1.) * (a + (b-a) * fraction[slab, None])
        rows *= gains


def apply_shading(image, maps, colors, shape, left, top, cancelled):
    columns = shading_columns(maps, colors, shape[1], left, image.shape[1])
    shade_rows(image, columns, shape[0], top, cancelled)


def rw2_camera_matrix(path):
    if path is None or Path(path).suffix.lower() != '.rw2':
        return None
    # RW2 uses TIFF IFD entries and the little-endian Panasonic magic 0x55.
    # Read only Make and Model from the first IFD.
    with Path(path).open('rb') as stream:
        header = stream.read(8)
        if len(header) != 8 or header[:4] != b'IIU\0':
            return None
        location, = struct.unpack_from('<I', header, 4)
        stream.seek(location)
        length = stream.read(2)
        if len(length) != 2:
            return None
        count, = struct.unpack('<H', length)
        entries = stream.read(count * 12)
        if len(entries) != count * 12:
            return None
        identity = {}
        for tag, kind, size, value in struct.iter_unpack('<HHI4s', entries):
            if tag not in (271, 272) or kind != 2 or not 1 <= size <= 64:
                continue
            if size > 4:
                stream.seek(int.from_bytes(value, 'little'))
                value = stream.read(size)
            if len(value) >= size:
                identity[tag] = value[:size].rstrip(b'\0 ')
    if identity == {271: b'Panasonic', 272: b'DC-L10'}:
        return DC_L10_XYZ_TO_CAMERA
    return None


def camera_to_working(xyz):
    converted = xyz.astype('d') @ SRGB_XYZ
    row_sum = converted.sum(1, keepdims=True)
    normalized = converted / np.where(abs(row_sum) > 1e-8, row_sum, 1)
    if np.isfinite(normalized).all() and abs(determinant3(normalized)) >= 1e-6:
        return inverse3(normalized).astype('f')
    return None


def linear_basis(xyz):
    # This is a fixed change of coordinates, with ONE radiometric scale.
    # Retain scene chromaticity. Never adapt a scene white in the decoder.
    cam = np.asarray(xyz, 'd') @ SRGB_XYZ
    scale = cam[1].sum()
    if not np.isfinite(cam).all() or scale <= 0 or abs(determinant3(cam)) < 1e-8:
        raise ValueError('无效的 RAW 色彩矩阵。')
    return (inverse3(cam)*scale).astype('f')


def fixed_matrix(raw):
    if hasattr(raw, 'working_basis'):
        return raw.working_basis
    path=getattr(raw,'path',None)
    if path and Path(path).suffix.lower()=='.dng':
        # LibRaw can interpolate embedded DNG profiles using the capture
        # neutral. Select the fixed colorimetric basis directly instead.
        import linear_dng
        with tifffile.TiffFile(path) as f:
            tags=dict(f.pages[0].tags.items())
            if f.pages[0].pages:
                for p in f.pages[0].pages:
                    if p.photometric in (32803,34892):
                        tags.update(p.tags.items())
                        break
            if 50721 in tags or 50722 in tags:
                return linear_dng.fixed_matrix(tags, baseline=False)
    xyz=getattr(raw,'rgb_xyz_matrix',None)
    if xyz is not None and abs(determinant3(xyz[:3]))>1e-8:
        return linear_basis(xyz[:3])
    fixed=rw2_camera_matrix(path)
    if fixed is not None:
        return linear_basis(fixed)
    # Older adapters may expose only a static transform.
    matrix=raw.color_matrix[:,:3].copy()
    if not np.isfinite(matrix).all() or abs(determinant3(matrix))<1e-6:
        raise ValueError('缺少固定的 RAW 色彩矩阵。')
    return matrix.astype('f')


def recovery_coordinates(matrix):
    """Fixed scale for the highlight solver, never a scene WB estimate.

    A neutral fallback inside reconstruct must map to equal working RGB.
    Recover in these coordinates and undo scaling on return. No file white
    point or target AWB is involved. For valid channels keep original bits.
    """
    axis = inverse3(matrix.astype('d')).sum(axis=1)
    if not np.isfinite(axis).all() or np.min(axis)<=0:
        raise ValueError('固定矩阵不能表示中性高光。')
    return (axis[1]/axis).astype('f')


def spectral_recover(image,bounds,sites,matrix,cancelled):
    if cancelled():raise InterruptedError("已取消")
    if not sites.any():
        return None
    scale=recovery_coordinates(matrix)
    # Work at native resolution. Only write back components the original
    # solver actually changed, including its own soft recovery boundary.
    patch=np.multiply(image,scale,order="C")
    loss=capture.reconstruct(patch,bounds[:3]*scale,sites,cancelled)
    for y in range(0,len(image),128):
        if cancelled():raise InterruptedError('已取消')
        part=image[y:y+128]
        corrected=patch[y:y+128]
        np.divide(corrected,scale,out=part,where=corrected!=part*scale)
    return loss


def read(raw,quick,cancelled,progress=None,quick_edge=640,speed=None,retain=None,retain_clipping=None,record=None,*,spectral=False):
    sizes=raw.sizes;pattern=raw.raw_pattern;desc=raw.color_desc.rstrip(b'\0')
    if pattern is None or pattern.shape!=(2,2) or desc not in (b'RGBG',b'RGB') or abs(sizes.pixel_aspect-1)>1e-4 or (sizes.iheight,sizes.iwidth)!=(sizes.height,sizes.width):return None
    plane=raw.raw_image_visible
    if plane.ndim!=2:return None
    pat=np.array([[raw.raw_color(sizes.top_margin+row,sizes.left_margin+col) for col in range(2)] for row in range(2)])
    colors=np.array([b'RGB'.index(desc[item]) for item in pat.ravel()]).reshape(2,2)
    if not any(np.array_equal(np.roll(colors,(row,col),(0,1)),GRBG) for row in range(2) for col in range(2)):return None
    calibration = capture.Calibration.resolve(raw,plane,pat)
    black, white = calibration.black, calibration.reference
    if spectral:
        matrix=fixed_matrix(raw)
        wb=np.ones(4,'f')
    else:
        wb = np.asarray(raw.camera_whitebalance,'f')
        if not np.all(np.isfinite(wb[:3]) & (wb[:3]>0)):wb=np.asarray(raw.daylight_whitebalance,'f')
        if not np.all(np.isfinite(wb[:3]) & (wb[:3]>0)):raise ValueError('缺少可用的相机白平衡。')
        wb=wb/wb[1];wb[3]=wb[3] if np.isfinite(wb[3]) and wb[3]>0 else 1.;gain=float(wb.max());matrix=raw.color_matrix[:,:3].copy()
        if not np.isfinite(matrix).all() or abs(determinant3(matrix))<1e-6:
            matrix = camera_to_working(raw.rgb_xyz_matrix[:3])
            if matrix is None:
                profile = rw2_camera_matrix(getattr(raw, 'path', None))
                if profile is not None:
                    matrix = camera_to_working(profile)
            if matrix is None:
                raise ValueError('缺少可用的相机色彩矩阵。')
    bounds = calibration.channel_bounds(wb)
    if record is not None:
        record['calibration']=calibration
    gain = float(bounds.max())
    signal,observed=camera_mosaic(plane,pat,colors,black,white,wb,gain,cancelled)
    if record is not None:
        record['network_gain'] = gain
        record['observed_rgb'] = tuple(float(c/65535) for c in observed)
        record['network_at_limit'] = int(np.count_nonzero(signal>=1))
    image=demosaic(signal,colors,gain,cancelled,progress=progress,speed=speed);del signal
    left,top,width,height=raw.visible_crop;left-=sizes.left_margin;top-=sizes.top_margin
    flip=int(sizes.flip)
    if width <= 0 or height <= 0 or not (0 <= left <= sizes.width-width and 0 <= top <= sizes.height-height):
        left,top,width,height=0,0,sizes.width,sizes.height
    def orient(array):
        if flip&4:array=array.swapaxes(0,1)
        if flip & (1 if flip&4 else 2):array=array[::-1]
        if flip & (2 if flip&4 else 1):array=array[:,::-1]
        return array
    sites = calibration.evidence(plane,pat,top,left,height,width,cancelled)
    image = np.ascontiguousarray(image[top:top+height,left:left+width])
    if spectral:
        uncertainty = spectral_recover(image,bounds,sites,matrix,cancelled)
    else:
        uncertainty = capture.reconstruct(image,bounds,sites,cancelled)
    if record is not None:
        record['loss_counts'] = tuple(int(np.count_nonzero(sites[...,i]==255)) for i in range(4))
        record['all_lost_cells'] = int(np.count_nonzero(sites.min(axis=2)==255))
        record['cell_count'] = sites.shape[0]*sites.shape[1]
    if retain_clipping is not None:
        retain_clipping(None if uncertainty is None else np.ascontiguousarray(orient(uncertainty)))
    shading = read_shading(getattr(raw,'path',None),plane.shape)
    if shading:
        apply_shading(image,shading,colors,plane.shape,left,top,cancelled)
    image = np.ascontiguousarray(orient(image))
    if retain:retain(image,matrix)
    return to_working(image,matrix,quick_edge if quick else None,cancelled,inplace=retain is None)

def to_working(image,matrix,edge,cancelled,inplace=False):
    if edge and max(image.shape[:2])>edge:
        scale=edge/max(image.shape[:2]);image=cv2.resize(image,(max(1,round(image.shape[1]*scale)),max(1,round(image.shape[0]*scale))),interpolation=cv2.INTER_AREA);inplace=True
    output=image if inplace else np.empty_like(image)
    for top in range(0,len(image),128):
        if cancelled():raise InterruptedError('已取消')
        rows=image[top:top+128];output[top:top+len(rows)]=rows@matrix.T
    return output
