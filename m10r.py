"""Portable M10-R color calculation from the manufacturer's calibration tables.
Uses no Adobe DCP, target image notes or AnyCam executable code."""
from pathlib import Path
import numpy as np
import hashlib
import struct
import cv2
from sensor import inverse3
import m9_spectral as sp

root=sp.ASSETS.parent/'m10r'
def verified(name, expected):
    file=root/name
    if hashlib.sha256(file.read_bytes()).hexdigest()!=expected:
        raise ValueError('M10-R 组件校验失败 '+name)
    return file

verified('M10R_color.npz','bb21296c64ba3a05eee4962d8ce744487a3952f3b659d8796bb6497a3a278060')
verified('M10R_cc.npz','a878c74fa91edb2f3fe2764c97d2c00665997727eacf848c3937f53200ce50c8')
t=dict(np.load(root/'M10R_color.npz'))
constants=dict(np.load(root/'M10R_cc.npz'))
info=t['cm']
# 40.26.35.51, directory entry 74, B2Y_CC0_CA9_CM.bin. Keep the
# illuminant endpoints, Q shifts and matrices together for both directions.
CM_SHA256='0411bd3396346d04b3cfd8227cda353df46a0b4cf55a779a7828739b9e93aec7'
if info.shape!=(3,11) or hashlib.sha256(info.astype('<i4').tobytes()).hexdigest()!=CM_SHA256:
    raise ValueError('M10-R 固件颜色矩阵校验失败')
M=np.ldexp(info[:2,:9].reshape(2,3,3).astype(float),-info[:2,9,None,None].astype(int))
temps=info[:2,10].astype(float)
iso=constants['isotherms']
norm=constants['norm']
directions=np.column_stack([np.ones(31),iso[:,3]])/norm[:,None]
bradford=constants['bradford']
bradford_i=constants['inverse']
white_ref=constants['D50']
def xyz(xy):
 x,y=xy
 return np.array([x,y,1-x-y])/y
def temp(xy):
 x,y=xy
 uv=np.array([4*x,6*y])/(3-2*x+12*y)
 # CIE 1960 uv follows 4x/(-2x+12y+3), 6y/(-2x+12y+3)

 d=(uv-iso[:,1:3]);dt=d[:,1]*directions[:,0]-d[:,0]*directions[:,1]
 k=np.searchsorted(-dt,0);i=max(1,min(30,int(k)))
 w=0 if i==1 else np.clip(-dt[i]/(dt[i-1]-dt[i]),0,1)
 mired=iso[i,0]*(1-w)+iso[i-1,0]*w
 ref=iso[i,1:3]*(1-w)+iso[i-1,1:3]*w
 theta=directions[i]*(1-w)+directions[i-1]*w
 return 1e6/mired,-3000*((uv-ref)@theta)/np.linalg.norm(theta)
def interpolate(k):
 a=np.clip((1/k-1/temps[1])/(1/temps[0]-1/temps[1]),0,1)
 return a*M[0]+(1-a)*M[1]
def rnd(x):return np.copysign(np.floor(np.abs(x)+.5),x).astype(int)
def solve(gain):
 neutral=256/np.asarray(gain)
 x=white_ref
 for step in range(15):
  m=interpolate(temp(x)[0])
  p=inverse3(m)@neutral
  y=p[:2]/p.sum()
  if np.abs(y-x).sum()<1e-7: x=y;break
  x=0.5*(x+y) if step==14 else y
 k,tint=temp(x);mat=interpolate(k)
 w=xyz(white_ref)
 adapt=bradford_i@np.diag(np.clip((bradford@xyz(x))/(bradford@w),0.1,10))@bradford
 a=mat@adapt
 q=t['xyz2pro'].reshape(3,3)@inverse3(a)@np.diag(neutral)
 def quantize(matrix):
  for scale in range(4):
   v=rnd(matrix*(512>>scale))
   if v.max()<=2047 and v.min()>=-2048:break
  return np.r_[v.clip(-2048,2047).ravel(),scale,int(k)]
 return np.stack([quantize(q),quantize(t['pro2rgb'])]),rnd(np.r_[k,tint,x*10000])

SSF_SHA='aa10c13f15c8f009360aa6373d3cdc2cb6cb3de413f4db61bea63ac496512ce2'
METER_SHA256='bc3030fc7da787d2962c33409fa92ebc2643526f54cd65c05faa4e0b3b49760a'
CALIBRATION='M10-R PB01-29'


def firmware_response(prior):
    """Constrain one nonnegative SSF to both firmware neutral responses.

    The matrices predict camera coordinates for known illuminants. They
    don't identify the spectral shape. Hold the predicted green fixed and
    give R and B exactly two degrees of freedom each, log gain and slope.
    Neither the scene nor the result of AWB enters this calculation.
    """
    lights=np.stack([sp.illumination(k) for k in temps])
    white=np.stack([interpolate(k) @ (light @ sp.OBS['xyz'])
                    for k,light in zip(temps,lights)])
    ratios=white/white[:,1:2]
    curve=np.array(prior,dtype=float,copy=True)
    if (curve.shape!=(len(sp.NM),3) or not np.isfinite(curve).all()
            or np.any(curve<0) or np.any(lights@curve<=0)):
        raise ValueError('M10-R 光谱形状无效')
    x=(sp.NM-550.)/100.
    for c in (0,2):
        desired=ratios[:,c]*(lights@curve[:,1])
        for _ in range(12):
            weighted=lights*curve[:,c]
            summed=weighted.sum(axis=1)
            residual=np.log(desired/summed)
            if np.max(np.abs(residual))<1e-13:
                break
            jacobian=np.column_stack((np.ones(2),(weighted@x)/summed))
            gain,slope=np.linalg.solve(jacobian,residual)
            curve[:,c]*=np.exp(gain+slope*x)
    actual=lights@curve
    if not np.allclose(actual/actual[:,1:2],ratios,rtol=0,atol=1e-10):
        raise ValueError('M10-R 固件双光源响应校验失败')
    return curve/curve.max()


def response():
    data=np.loadtxt(verified('spectral_estimate.csv',SSF_SHA),delimiter=',',skiprows=1)
    prior=np.stack([np.interp(sp.NM,data[:,0],v,left=0,right=0) for v in data[:,1:].T],1)
    curve=firmware_response(prior)
    # Identify the actual calibrated response, separately from the prior.
    active=np.rint(curve*1e10).astype('<i8').tobytes()
    return curve,hashlib.sha256(active).hexdigest()

def statistics(signal):
    # Crop-free rectangular average bins. Clip the simulated sensor before
    # averaging. The virtual sensor has two equal green sites.
    rgb=np.rint(np.clip(signal,0,1)*16383).astype('f')
    return np.rint(cv2.resize(rgb,(64,64),interpolation=cv2.INTER_AREA)).astype('<u2')

def auto(cells, brightness):
    """Run only the verified CA9 still-AWB calculation in private memory."""
    import subprocess
    if cells.shape!=(64,64,3) or cells.dtype!=np.uint16 or cells.max()>16383:
        raise ValueError('M10-R 统计格式错误')
    verified('unicorn.dll','010d85dce84b8f6ffaec3d5420f1b5f7768f859eb831be574c7da23e656ee8f1')
    helper=verified('M10R-meter.exe',METER_SHA256)
    packet=struct.pack('<h',brightness)+cells.astype('<u2',copy=False).tobytes()
    try:
        result=subprocess.run([str(helper)],input=packet,capture_output=True,timeout=8,
                              cwd=root,creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError,subprocess.TimeoutExpired) as exc:
        raise RuntimeError('M10-R 白平衡组件无法完成计算。') from exc
    if result.returncode or len(result.stdout)!=12:
        raise RuntimeError(f'M10-R 白平衡计算失败 ({result.returncode})')
    gains=struct.unpack('<3i',result.stdout)
    if not 0 < min(gains) <= max(gains) <= 65535:
        raise ValueError('M10-R 白平衡数值无效')
    return gains


def color(gains):
    matrices,details=solve(gains)
    pair=[v[:9].reshape(3,3).astype('f')/(512>>int(v[9])) for v in matrices]
    return pair,int(details[0])

codes=t['gamma'].astype('f')/16383
linear=np.where(codes<=.04045,codes/12.92,((codes+.055)/1.055)**2.4)
def develop(signal,gains,matrices):
    first,second=matrices
    raw=np.rint(np.clip(signal,0,1)*16383)
    pro=np.clip((raw*(np.asarray(gains,'f')/256.))@first.T,0,16383)
    idx=(np.clip(pro@t['tonew'].astype('f'),0,16383)*.5).astype('i')
    pro=np.clip(pro*(t['tones'][1,idx].astype('f')/32768)[...,None],0,16383)
    return linear[np.clip(pro@second.T,0,32767).astype('i')]
