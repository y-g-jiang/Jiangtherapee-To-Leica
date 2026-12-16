"""Sensor-domain evidence. All calibration and validity decisions precede rendering."""
from dataclasses import dataclass

import cv2
import numpy as np

import highlights


def smoothstep(x):
    x = np.clip(x, 0., 1.)
    return x * x * (3 - 2 * x)


def loss(level):
    # A narrow feather in measured (black-subtracted) units, never display RGB.
    return np.rint(255 * smoothstep((level - .970) / .025)).astype('u1')


@dataclass(frozen=True)
class Calibration:
    black: np.ndarray
    reference: np.ndarray
    ceiling: np.ndarray
    nominal_maximum: int

    @classmethod
    def resolve(cls, raw, plane, pattern):
        black = np.asarray(raw.black_level_per_channel, 'f')
        maximum = raw.white_level
        levels = raw.camera_white_level_per_channel
        ref = np.asarray([maximum]*4 if levels is None else levels, 'f')
        ref = np.where(ref>0,ref,maximum).astype('f')
        if np.any(~np.isfinite(ref)) or np.any(ref <= black):
            raise ValueError('Invalid black/white calibration')
        ceiling = ref.copy()
        # Promote a lower reference only when a population accumulates at
        # the independent code ceiling. A single hot pixel cannot promote it.
        for y, x in np.ndindex(2, 2):
            i = pattern[y,x]
            if maximum <= ref[i]:
                continue
            sites = plane[y::2,x::2]
            limit = max(16, sites.size // 200000)
            if np.count_nonzero(sites >= maximum - 1) >= limit:
                ceiling[i] = maximum
        return cls(black, ref, ceiling, maximum)

    def channel_bounds(self, wb):
        return np.asarray(wb, 'f') * (self.ceiling-self.black)/(self.reference-self.black)

    def evidence(self, plane, pattern, top, left, height, width, cancelled):
        # Track R, G1, G2, B independently, on the sensor's original lattice.
        if min(height,width)<2:
            raise ValueError("Invalid CFA crop")
        h, w = (height + 1)//2, (width + 1)//2
        result = np.empty((h,w,4), 'u1')
        for y,x in np.ndindex(2,2):
            i = pattern[(top+y)%2,(left+x)%2]
            values = plane[top+y:top+height:2,left+x:left+width:2]
            for row in range(0,len(values),256):
                if cancelled():
                    raise InterruptedError('已取消')
                strip = values[row:row+256]
                result[row:row+len(strip),:strip.shape[1],2*y+x] = loss(
                    (strip-self.black[i])/(self.ceiling[i]-self.black[i]))
            if values.shape[0] < h:
                result[-1,:,2*y+x] = result[-2,:,2*y+x]
            if values.shape[1] < w:
                result[:,-1,2*y+x] = result[:,-2,2*y+x]
        p = np.roll(pattern,(-top%2,-left%2),axis=(0,1)).ravel()
        rgb = np.array([0,1,2,1])[p]
        return result[..., np.argsort(rgb,kind='stable')]


def channel_loss(sites):
    if sites.shape[2] == 3:
        return sites
    # Keep the remaining green anchor if either phase is still reliable.
    return np.stack((sites[...,0],np.minimum(sites[...,1],sites[...,2]),sites[...,3]),axis=2)


def _nearby_colour(camera, losses, bounds):
    """Local chromaticity estimates from bright, measured, non-edge donors.

    No propagation through a chain of invented pixels. Bounded kernel support
    makes the result independent of the output tile partition.
    """
    peak = np.max(camera / bounds, axis=2)
    valid = np.max(losses,axis=2)==0
    donors = cv2.erode(valid.astype('u1'),np.ones((3,3),'u1'))
    weight = donors * smoothstep((peak-.62)/.28)
    ratio = camera / np.maximum(camera.mean(axis=2,keepdims=True),1e-6)
    # Exclude abrupt hue discontinuities; deep unsupported cores fade to grey.
    local = cv2.blur(ratio,(3,3))
    weight *= 1-smoothstep((np.max(np.abs(ratio-local),axis=2)-.04)/.14)
    def mean(v):
        return cv2.GaussianBlur(v,(25,25),4.)
    support = mean(weight)
    color = mean((ratio-1)*weight[...,None]) / np.maximum(support[...,None],1e-6)
    confidence = smoothstep(support/.18)
    return color*confidence[...,None]


def reconstruct(camera, bounds, evidence, cancelled):
    """Return a map of chroma uncertainty and update camera RGB in place.

    The native solver proposes missing components. Measured components take
    precedence. A completely lost cell has no RGB anchor, even if BayerNet
    returned a value just below a clipping threshold.
    """
    bounds = np.ascontiguousarray(bounds[:3],dtype='f')
    if cancelled():
        raise InterruptedError('已取消')
    losses = channel_loss(evidence)
    if not losses.any():
        return None
    height,width = camera.shape[:2]
    # Estimation requires ANY surviving anchor. New colour from a model
    # requires a COMPLETE measurement. These tests have opposite extrema.
    full = losses.min(axis=2)
    uncertain = losses.max(axis=2)
    half = losses.shape[:2] != camera.shape[:2]
    # The camera buffer also holds the original anchors. Only the native
    # proposal needs its own copy. No preview or display-domain quantities.
    proposed = camera.copy()
    if min(height,width) >= 32 and np.any(uncertain>full):
        highlights.recover(proposed,bounds,bounds*65535,cancelled)
    if half:
        if losses.shape[:2] != ((height+1)//2,(width+1)//2):
            raise ValueError("Evidence and image coordinates disagree")
        uncertain = cv2.resize(uncertain,(losses.shape[1]*2,losses.shape[0]*2),
                               interpolation=cv2.INTER_LINEAR)[:height,:width]
    for start in range(0,height,192):
        if cancelled():
            raise InterruptedError('已取消')
        end=min(height,start+192)
        a,b=max(start-16,0),min(end+16,height)
        if half:
            part=losses[a//2:(b+1)//2]
            if not part.any():
                proposed[start:end]=camera[start:end]
                continue
            part=cv2.resize(part,(losses.shape[1]*2,len(part)*2),interpolation=cv2.INTER_LINEAR)[:b-a,:width]
        else:
            part=losses[a:b]
            if not part.any():
                proposed[start:end]=camera[start:end]
                continue
        src=camera[a:b]
        weights=part.astype('f')/255
        missing=weights.min(axis=2)
        # In the fully lost case no per-channel native prediction can be
        # trusted. Use the lower bound and coherent nearby measured colour.
        candidate=src+weights*(proposed[a:b]-src)
        if missing.any():
            tint=_nearby_colour(src,part,bounds)
            # Solve the minimum scene intensity compatible with the
            # censored measurements along the estimated colour direction.
            # With no support this is a neutral at max(bounds), independent
            # of any overshoot, undershoot or texture invented by a network.
            direction=np.maximum(1+tint,1e-4)
            intensity=np.max(bounds/direction,axis=2,keepdims=True)
            restored=direction*intensity
            alpha=missing[...,None]
            candidate=(1-alpha)*candidate+alpha*restored
        core=slice(start-a,end-a)
        proposed[start:end]=candidate[core]
    camera[:]=proposed
    return uncertain
