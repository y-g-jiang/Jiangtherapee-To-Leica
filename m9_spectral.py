"""Non-negative 81-band spectral recovery. Preintegrate before interpolating.

The recovered quantity is spectral shape per unit sum of the three input
channels. Scale is carried independently, including above display white.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import sys

import cv2
import numpy as np

ASSETS = Path(__file__).resolve().parent / 'assets' / 'm9'
# onsemi KAF-18500/D Fig. 6 with S8612. Radiometric response already
# includes the wavelength factor; use a single normalization for all channels.
FACTORY_SSF = ASSETS / 'kaf18500_energy.csv'
FACTORY_SHA256 = '49c54e7cfabfa957ec55eac28b34deb790ac72e4de58e5a729b8d8a658ae24f3'
ROOT = Path(sys.executable).parent if getattr(sys, 'frozen', False) else ASSETS.parents[1]
NM = np.arange(380, 781, 5)
N = 192  # exact neutral knot, whole triangle incl. duplicated boundary
with np.load(ASSETS / 'observer.npz') as data:
    OBS = dict(data)


def read_ssf(path):
    # Preserve ratios between channels. Do not independently peak-normalize.
    if path.stat().st_size > 512000:
        raise ValueError(f'响应文件过大 {path.name}')
    buf = path.read_bytes()
    try:
        import io
        stream = io.StringIO(buf.decode('utf-8-sig'))
        if stream.readline().strip().lower() != 'wavelength_nm,red,green,blue':
            raise ValueError
        a = np.loadtxt(stream, delimiter=',', ndmin=2)
        if (a.shape[1] != 4 or not np.isfinite(a).all() or a[0,0] > 380 or a[-1,0] < 780
                or np.any(np.diff(a[:,0]) <= 0) or np.diff(a[:,0]).max() > 20
                or a[:,1:].min() < 0):
            raise ValueError
        ssf = np.stack([np.interp(NM,a[:,0],col) for col in a[:,1:].T],1)
        if ssf.max() <= 0 or np.linalg.cond(ssf / ssf.max()) > 1000:
            raise ValueError
        return ssf / ssf.max(), hashlib.sha256(buf).hexdigest()
    except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
        raise ValueError(f'{path.name} 需要 380–780 nm 有效三通道能量响应，间距不超过 20 nm') from exc


def factory_ssf():
    """Unmodified sensor data, before scaling to the M9 camera code space."""
    response, digest = read_ssf(FACTORY_SSF)
    if digest != FACTORY_SHA256:
        raise ValueError('KAF-18500 典型响应校验失败，请重新解压完整包。')
    return response, digest


def m9_response():
    """Match the fixed M9 D65 neutral while preserving all three QE shapes.

    OBS['targets'] is [A, D65], derived from the M9's two ColorMatrices
    and the CIE observer on this grid. This is independent of the photo,
    the unknown scene illuminant and the BF547's two AWBCALI references.
    """
    sensor, _ = factory_ssf()
    white = OBS['D65'] @ sensor
    neutral = OBS['targets'][1]
    if (not np.isfinite(neutral).all() or np.any(neutral <= 0)
            or not np.allclose(neutral, [.44161791, 1., .83670395], rtol=0, atol=1e-7)):
        raise ValueError('M9 D65 机身坐标校验失败')
    scale = neutral * (white[1] / white)
    response = sensor * scale
    # Hash the active response separately from the source chart. Canonical
    # fixed-point values avoid hashing BLAS summation noise across platforms.
    data = np.rint(response * 1e10).astype('<i8').tobytes()
    return response, hashlib.sha256(data).hexdigest()


def normalize(v):
    return v / v.sum(axis=0, keepdims=True)


def illumination(kelvin):
    if kelvin == 6504:
        return OBS['D65']
    if kelvin == 2856:
        return OBS['A']
    # Continuous interpolation of standard spectra on reciprocal temperature.
    keys = OBS['temperatures']
    i = min(len(keys)-1, max(1, np.searchsorted(keys, kelvin)))
    a,b = keys[i-1:i+1]
    weight = np.clip((1/kelvin-1/a)/(1/b-1/a), 0, 1)
    return (1-weight)*OBS['lights'][i-1]+weight*OBS['lights'][i]


def recover(colors, observer):
    """Local reflectance prior and constrained least squares, rows sum to 1."""
    colors = np.asarray(colors, np.float64)
    samples = OBS['reflectances']
    obs = normalize(observer)
    samples = samples / (samples @ obs).sum(1,keepdims=True)
    centers = samples @ obs
    C = samples.T @ samples / len(samples) + np.eye(len(obs)) * (.002/9)
    inv = np.linalg.solve(obs.T @ C @ obs, obs.T @ C)
    pinv = np.linalg.pinv(obs)
    # Make the neutral spectrum constant and continuous around gray.
    def prior(rgb):
        dist2 = (rgb**2).sum(1,keepdims=True) + (centers**2).sum(1) - 2*rgb@centers.T
        w = (.01 + 9*np.maximum(dist2,0)) ** (-1.7)
        return (w @ samples) / w.sum(1,keepdims=True)
    neutral = np.full((1,3),1/3)
    base = prior(neutral)
    for start in range(0,len(colors),1024):
        rgb = colors[start:start+1024]
        blend = np.exp(-120*np.sum((rgb-neutral)**2,1,keepdims=True))
        s = .85*(prior(rgb) + blend*(1/3-base)) + .15/3
        s += (rgb-s@obs) @ inv
        # Project out-of-gamut solutions onto the non-negative cone.
        for _ in range(256 if np.any(obs < 0) else 32):
            idx = np.flatnonzero(s.min(1) < -1e-8)
            if not len(idx):
                break
            pos = np.maximum(s[idx],0)
            s[idx] = pos + (rgb[idx]-pos@obs) @ pinv
        yield np.maximum(s,0)


def loci(n):
    y,x = np.tril_indices(n+1)
    return n-y, x, np.column_stack([x,n-y,y-x])/n


def grid(observer, n=N):
    return np.concatenate(list(recover(loci(n)[2],observer))).astype('f')


@lru_cache(maxsize=1)
def d65_grid():
    return np.load(ASSETS/'daylight.npy',mmap_mode='r',allow_pickle=False)


def table(light, target, *, split_green=True):
    # Integrate the 81-band radiance basis against the target response.
    # Interpolation of these integrals commutes with spectral integration.
    spectra = d65_grid()
    y,x,_ = loci(N)
    lut = np.zeros((N+1,N+1,4),np.float32)
    # Two greens are split symmetrically around the mean QE. The 4th channel
    # is Gr for the AWB samples, the second channel is the green pair mean.
    ratio = OBS['gr_ratio'] if split_green else 1.
    vec = np.column_stack((target,target[:,1]*ratio))*light[:,None]
    values = spectra @ (vec/vec[:,1].sum()).astype('f')
    lut[y,x] = values
    # Continue the plane one cell beyond the diagonal for bilinear sampling.
    i = np.arange(1,N+1)
    j = N+1-i
    lut[i,j] = lut[i-1,j] + lut[i,j-1] - lut[i-1,j-1]
    return lut


def sample(rgb, lut, *, stats=False):
    rgb = np.maximum(rgb,0)
    power = rgb[...,0]+rgb[...,1]+rgb[...,2]
    factor = np.float32(N)/np.maximum(power,np.float32(1e-12))
    coords = rgb[...,:2]*factor[...,None]
    # OpenCV's CPU remap requires both destination dimensions < 32767.
    def mapped(uv):
        return cv2.remap(lut,uv,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    data = (mapped(coords) if coords.shape[1]<32767 else
            np.concatenate([mapped(c) for c in np.array_split(coords,1+coords.shape[1]//32000,1)],1))
    if stats:
        data[...,1] = data[...,3]
    return data[...,:3]*power[...,None]
