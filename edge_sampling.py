"""Vivid same-side coefficient sampling. All offsets are in statistics cells."""
from functools import lru_cache
from pathlib import Path
import ctypes as ct
import platform
import sys

import cv2
import numpy as np


@lru_cache(None)
def native():
    if sys.platform not in ('win32', 'darwin'):
        return None
    name = 'jtl-edge-win.dll' if sys.platform == 'win32' else f'jtl-edge-{platform.machine()}.dylib'
    try:
        lib = ct.CDLL(str(Path(__file__).resolve().parent/'assets'/name))
        ptr = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        lib.displacement.argtypes = [ct.c_int]*3+[ptr]*4+[ct.c_int,ptr,ct.c_float,ptr]
        lib.sample.argtypes = [ct.c_int]*4+[ptr]*3
        lib.sample.restype = lib.displacement.restype = None
        return lib
    except (OSError, AttributeError):
        return None


def check(cancelled):
    if cancelled():
        raise InterruptedError('已取消')


# A support cell spans eight analysis pixels, irrespective of output scale.
def taps():
    axis = np.rint(np.linspace(-29,29,11)).astype(int)
    return np.array([(i,j,np.exp(-(i*i+j*j)/(2*(8*1.45)**2)))
                     for i in axis for j in axis if i*i+j*j<=29**2], dtype='f')


TAPS = taps()
NORM = float(TAPS[:,2].sum(dtype='d'))


def moments(scene, size, encode, cancelled):
    """Build one global field, independent of tile size and scheduling."""
    h,w = scene.rgb.shape[:2]
    gw,gh = size
    if h*w <= 4_000_000:
        image = cv2.resize(scene.model_input(), size, interpolation=cv2.INTER_AREA)
    else:
        # Reduce one axis at a time to avoid another full-size RAW buffer.
        image = np.empty((h,gw,3),'f')
        for y in range(0,h,128):
            check(cancelled)
            rows = scene.crop(slice(y,y+128)).model_input()
            image[y:y+len(rows)] = cv2.resize(rows,(gw,len(rows)),interpolation=cv2.INTER_AREA)
        image = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    check(cancelled)
    x = encode(image)*255
    def blur(a):
        return cv2.GaussianBlur(a,(0,0),8*.56,borderType=cv2.BORDER_REPLICATE)
    mu = blur(x)
    var = np.maximum(blur((x*x).mean(-1))-(mu*mu).mean(-1),0)
    return np.dstack((mu,var)).astype('f',copy=False)


def reference(rgb,grid,x,y,cancelled):
    # Confidence tends to zero for a good fit at home or poor alternatives.
    total = np.zeros(x.shape,'f')
    out = np.zeros((*x.shape,2),'f')
    for i,j,spatial in TAPS:
        check(cancelled)
        p = cv2.remap(grid,x+i,y+j,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        err = np.square(p[:,:,:3]-rgb).mean(-1)+p[:,:,3]
        support = cv2.exp(err/np.float32(-98))
        if i==j==0:
            home = support
        wt = support*spatial
        out[:,:,0] += wt*i
        out[:,:,1] += wt*j
        total += wt
    return out*(((1-home)*total)/(total*total+np.float32((NORM/8)**2)))[:,:,None]


def displacement(source,grid,xx,yy,width,height,encode,cancelled):
    h,w = grid.shape[:2]
    # Coordinates of padded pixels use the closest real query.
    def axis(a,span,n):
        p = (a.clip(0,n-1).astype('f')+.5)*np.float32(span/n)-.5
        return np.rint(p*32)/32
    x,y = np.meshgrid(axis(xx,w,width),axis(yy,h,height))
    rgb = np.ascontiguousarray(encode(source)*255,dtype='f')
    check(cancelled)
    lib = native()
    if lib is None:
        return reference(rgb,grid,x,y,cancelled)
    out = np.empty((*x.shape,2),'f')
    lib.displacement(x.size,w,h,rgb,grid,x,y,len(TAPS),TAPS,NORM,out)
    return out


def sample(field,uv):
    """Bilinear guide lookup, border replication, half-pixel convention."""
    h,w,c = field.shape
    out = np.empty((1,c,*uv.shape[:2]),'f')
    lib = native()
    if lib is not None:
        lib.sample(uv.size//2,w,h,c,np.ascontiguousarray(field),uv,out)
    else:
        x = (uv[:,:,0]*w-.5).clip(0,w-1)
        y = (uv[:,:,1]*h-.5).clip(0,h-1)
        ix,iy = x.astype('i'),y.astype('i')
        jx,jy = np.minimum(ix+1,w-1),np.minimum(iy+1,h-1)
        tx,ty = (x-ix).astype('f')[:,:,None],(y-iy).astype('f')[:,:,None]
        a = field[iy,ix]*(1-tx)+field[iy,jx]*tx
        b = field[jy,ix]*(1-tx)+field[jy,jx]*tx
        out[0] = (a*(1-ty)+b*ty).transpose(2,0,1)
    return out
