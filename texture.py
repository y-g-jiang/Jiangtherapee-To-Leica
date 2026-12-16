from PIL import Image
import cv2
import numpy as np
import m9_grain

def source_iso(path):
    try:
        with Image.open(path) as image:
            exif=image.getexif();sub=exif.get_ifd(34665)
            for tag in (34855,34867,34866):
                value=sub.get(tag,exif.get(tag));value=value[0] if isinstance(value,(list,tuple)) and value else value
                if value and 0<float(value)<65535:return round(float(value))
    except (OSError,ValueError,KeyError,IndexError,TypeError,OverflowError,SyntaxError):pass
    return 400

def _pass(uv,axis,scale):
    # One joint range weight for Cb and Cr prevents colour fringes.
    pad=[(0,0)]*3
    pad[axis]=(4,4)
    padded=np.pad(uv,pad,mode='edge')
    diff=np.zeros_like(uv)
    total=np.ones(uv.shape[:2],'f')
    for off in (-4,-3,-2,-1,1,2,3,4):
        spatial=(1.,.95,.82,.64,.45)[abs(off)]
        region=[slice(None)]*3
        region[axis]=slice(4+off,4+off+uv.shape[axis])
        delta=padded[tuple(region)]-uv
        d2=delta[...,0]**2+delta[...,1]**2
        weight=spatial*cv2.exp(-d2*scale).reshape(total.shape)
        diff+=delta*weight[...,None]
        total+=weight
    return uv+diff/total[...,None]


def chroma(linear,amount,speed=None):
    if not amount:return linear
    if speed is not None and getattr(speed,'compute',None) is not None:
        try:
            return speed.compute.chroma(linear,amount)
        except (RuntimeError,MemoryError,OSError) as exc:
            speed.failure=str(exc)
            speed.compute=None
            raise ChromaRetry from exc
    encoded=np.where(linear<=.0031308,linear*12.92,1.055*np.maximum(linear,0)**(1/2.4)-.055)
    luma=encoded@np.array([.2126,.7152,.0722],'f')
    uv=np.stack(((encoded[...,2]-luma)/1.8556,(encoded[...,0]-luma)/1.5748),axis=2)
    scale=np.float32(1/(2*(amount*33/65535)**2))
    change=_pass(_pass(uv,1,scale),0,scale)-uv
    red=1.5748*change[:,:,1];blue=1.8556*change[:,:,0]
    delta=np.stack((red,-(.2126*red+.0722*blue)/.7152,blue),axis=2)
    limits=np.where(delta<0,encoded/np.maximum(-delta,1e-8),np.where(delta>0,np.maximum(1-encoded,0)/np.maximum(delta,1e-8),1))
    factor=limits.min(axis=2).clip(0,1)
    rgb=encoded+delta*factor[:,:,None]
    corrected=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055).clip(0)**2.4)
    return np.where(((factor>0)&np.any(delta!=0,axis=2))[...,None],corrected,linear)


class ChromaRetry(Exception):
    """Restart every strip on the CPU so the image has one precision path."""


def grain_strips(image,grade,iso):return m9_grain.strips(image,grade.grain_iso or iso,grade.grain/100.,73129)

def grain_preview(linear,grade,iso,full_scale):
    rgb=np.clip(np.where(linear<=.0031308,linear*12.92,1.055*np.maximum(linear,0)**(1/2.4)-.055),0,1)
    if grade.grain:
        pixels=np.rint(rgb*65535).astype('uint16');grain=np.concatenate(tuple(grain_strips(pixels,grade,iso)))
        rgb+=(grain.astype('f')-pixels)/(65535*max(1.,full_scale/1.7))
    return np.ascontiguousarray(np.rint(rgb*255).clip(0,255).astype('uint8'))

def preview_codes(codes,grade,iso,full_scale,*,high_precision=False):
    if not grade.grain:return codes if high_precision else np.rint(codes/np.float32(257)).astype('uint8')
    result=np.empty(codes.shape,'uint16' if high_precision else 'uint8')
    top=0;attenuation=1/max(1.,full_scale/1.7)
    for grain in grain_strips(codes,grade,iso):
        bottom=top+len(grain);base=codes[top:bottom]
        view=base+(grain.astype('f')-base)*attenuation
        if high_precision:result[top:bottom]=np.rint(view).clip(0,65535).astype('uint16')
        else:result[top:bottom]=np.rint(view/257).clip(0,255).astype('uint8')
        top=bottom
    return result
