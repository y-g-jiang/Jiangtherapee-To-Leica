"""Virtual M9 path. JTL contributes a scalar field only, after M9 development."""
from dataclasses import dataclass
import hashlib
import struct

import cv2
import numpy as np
import m9_awb as awb
import m9_spectral as sp
from pipeline import luminance, rgb_max

DIR = sp.ASSETS
# BF547 1.216, default writes 0xAFEE6 -> 0xABD08. No sample-body override.
CAL = (DIR/'cal.bin').read_bytes()
LOOK = (DIR/'look-body.bin').read_bytes()
if (hashlib.sha256(LOOK).hexdigest()!='08ff87bdaca64a36babe1d76b5fe4cf87de04f99189fefac6a9d013395fd51b4'
        or hashlib.sha256(awb.plane).hexdigest()!='3764cf63de0ff58f98dff5bd706aa542b80b8a9ddbd11821ac91bdc160f83a14'
        or len(CAL)!=16 or awb.h(CAL,0,8,'H') != (1857,3353,4152,4171,1550,1306,2453,2492)):
    raise ValueError('M9 显影参数校验失败')
MATRICES = np.frombuffer(LOOK,'<i4',count=90).reshape(5,2,3,3)
CURVES = np.frombuffer(LOOK,'u1',count=10240,offset=360).reshape(5,2048)
codes = CURVES.astype('f')/255
LINEAR = np.where(codes<=.04045,codes/12.92,((codes+.055)/1.055)**2.4)

# BF561 ordinary colour, ISO 160 (index 4). 14-bit codes include a
# 44-code pedestal. AWB statistics and the colour matrix see net codes.
BLACK = 44
SPAN = 16383 - BLACK


def net_codes(signal):
    raw = np.clip(signal, 0, 1) * np.float32(SPAN) + np.float32(BLACK)
    return np.rint(raw).astype(np.int32) - BLACK


def stats(rgb):
    # Virtual corrected 14-bit Gr-row windows. The first row and column
    # fall partly outside ActiveArea. No claim of reconstructing those sites.
    h,w=rgb.shape[:2]
    yy,xx=np.mgrid[:20,:30]
    u,v=np.mgrid[:4,:4]
    x=xx.ravel()[:,None]*174-30+2*v.ravel()
    y=yy.ravel()[:,None]*174-34+2*u.ravel()
    rows=[]
    for i,(dx,dy) in enumerate(((0,0),(1,0),(-1,1))):
        sx,sy=(x+dx+.5)/5216,(y+dy+.5)/3472
        if h>w:
            sx,sy=1-sy,sx
        cells=cv2.remap(rgb[...,i],(sx*w-.5).astype('f'),(sy*h-.5).astype('f'),
                        cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
        rows.append(net_codes(cells).sum(1)//16)
    return np.stack(rows,1).astype('<u2').tobytes()


@dataclass(frozen=True)
class Camera:
    label: str
    profiles: dict
    lut: np.ndarray
    auto: tuple
    samples: bytes
    brightness: int
    matrices: object = None
    kelvin: int = 0

    def response(self, scene):
        return sp.sample(scene,self.lut)

    @property
    def description(self):
        r,g,b=self.auto
        return f'光谱自动白平衡  R {r/g:.3f}  G 1  B {b/g:.3f}'+(f'  ·  {self.kelvin} K' if self.kelvin else '')


def brightness(green, span=16383):
    # A simulated meter, not an EXIF BV. The RAW alone cannot determine
    # absolute scene EV. Define 18% green as BV 6 and bound dark outliers.
    m=float(np.mean(green,dtype=np.float64))/span
    return int(round(256*np.clip(6+np.log2(max(m,1/span)/.18),-16,16)))


def estimate(signal, target):
    # Only input is the unbalanced target-sensor image. All calibration
    # constants are tied to the chosen virtual camera, never the capture.
    if target=='m10r':
        import m10r
        cells=m10r.statistics(signal)
        bv=brightness(cells[...,1])
        auto=m10r.auto(cells,bv)
        pair,k=m10r.color(auto)
        return auto,cells.tobytes(),bv,pair,k
    if target!='m9':
        raise ValueError('未知的目标相机')
    data=stats(signal)
    bv=brightness(np.frombuffer(data,'<u2')[1::3],SPAN)
    ctrl=bytearray(37)
    ctrl[9]=4  # virtual ISO 160, never the source ISO
    struct.pack_into('<h',ctrl,33,bv)
    return awb.solve(ctrl,CAL,data)[0],data,bv,None,0


def camera(photo,target='m9'):
    if getattr(photo,'spectral_raw',None) is False:
        raise ValueError('不能用徕卡生动底图计算光谱白平衡。')
    if target not in ('m9','m10r'):
        raise ValueError('未知的目标相机')
    if target in photo.record:
        return photo.record[target]
    if target=='m10r':
        import m10r
        path=sp.ROOT/'m9-profiles'/'M10-R.csv'
        external=path.is_file()
        ssf,digest=sp.read_ssf(path) if external else m10r.response()
        label='M10-R · 外部响应' if external else 'M10-R · 固件双光源标定'
    else:
        path=sp.ROOT/'m9-profiles'/'M9.csv'
        external=path.is_file()
        ssf,digest=sp.read_ssf(path) if external else sp.m9_response()
        label='M9 外部响应' if external else 'M9 · KAF-18500 · 机身 D65 标定'
    # The fixed D65 basis only parameterizes the spectral reconstruction.
    # Scene illumination is already present in the unbalanced linear values.
    lut=sp.table(sp.OBS['D65'],ssf,split_green=target=='m9')
    rgb=photo.preview_master if photo.preview_master is not None else photo.proxy[photo.crop]
    signal=sp.sample(rgb,lut,stats=True)
    result=Camera(label,{'target':digest},lut,*estimate(signal,target))
    photo.record[target]=result
    return result


def develop(signal, gains, saturation=2, contrast=2):
    # BF561 FFA02E90 truncates Q14, restores the pedestal and saturates
    # at 16383. FFA00F78 subtracts the pedestal again before the matrix.
    rgb=np.minimum(SPAN,(net_codes(signal)*np.asarray(gains,'i'))>>14)
    first=rgb[...,0]>=rgb[...,1]
    pair=MATRICES[saturation]
    index=rgb@pair[0].T
    other=rgb@pair[1].T
    np.copyto(index,other,where=~first[...,None])
    return LINEAR[contrast][np.clip(index>>16,0,2047)]


EPS=np.float32(1/4096)


def global_tone(frame,candidate,missing):
    # Estimate the shared tone curve in stops once over the whole photograph.
    # Never estimate it per export strip. Use a bounded stratified sample.
    from engine import decode
    region=tuple(slice(None,None,max(1,(n+511)//512)) for n in frame.rgb.shape[:2])
    base,transfer=frame.crop(region).display_range()
    a=np.log2(luminance(base)[...,0]+EPS)
    b=np.log2(luminance(decode(candidate[region].astype('f')/65535))[...,0]+EPS)
    weight=np.ones_like(a) if transfer is None else transfer
    if missing is not None:
        weight=weight*(1.-missing[region].astype('f')/255)
    index=np.rint((a+12)*8).astype('i').clip(0,96)
    def smooth(values):
        counts=np.bincount(index.ravel(),weights=values.ravel(),minlength=97)
        return cv2.GaussianBlur(counts[None,:],(17,1),2.4,borderType=cv2.BORDER_CONSTANT)[0]
    ratio=b-a
    tone=smooth(ratio*weight)/np.maximum(smooth(weight),1e-7)
    # Suppress outlier highlights and local shadows in the baseline.
    w=weight/np.maximum(1.,abs(ratio-tone[index])/.35)
    estimate=smooth(ratio*w)/np.maximum(smooth(w),1e-7)
    return np.interp(np.linspace(0,96,3073),np.arange(97),estimate).astype('f')


def relight(m9,base,jtl,curve,strength=100,missing=None,transfer=None):
    a=np.log2(luminance(base)[...,0]+EPS)
    b=np.log2(luminance(jtl)[...,0]+EPS)
    # A signed local EV residual. No learned RGB reaches the M9 color path.
    residual=b-a-curve[np.rint((a+12)*256).astype('i').clip(0,3072)]
    residual*=np.float32(strength/100)
    if missing is not None:
        residual*=1.-missing.astype('f')/255
    if transfer is not None:
        residual*=transfer
    gain=np.exp2(np.clip(residual,-2,2))
    ceiling=1/np.maximum(rgb_max(m9),EPS)
    return m9*np.minimum(ceiling,gain)[...,None]


def compose(context,grade,rgb,base,prediction,curve,missing,transfer):
    signal=context.response(rgb)
    if context.matrices is None:
        color=develop(signal,context.auto)
    else:
        import m10r
        color=m10r.develop(signal,context.auto,context.matrices)
    if not grade.strength:
        return color
    return relight(color,base,prediction,curve,grade.strength,missing,transfer)
