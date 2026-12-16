"""Photo development B -> automatic look L -> user finish F.

No camera, file format, white level or scene-linear RGB enters a look.
"""
from dataclasses import dataclass
import numpy as np

import darkroom
import texture

def rgb_min(a):
    return np.minimum(np.minimum(a[...,0],a[...,1]),a[...,2])


def rgb_max(a):
    return np.maximum(np.maximum(a[...,0],a[...,1]),a[...,2])


Y = np.array([.2126, .7152, .0722], 'f')


def luminance(rgb):
    # The green anchor makes Y(g,g,g) exactly g in float32.
    g = rgb[...,1:2]
    return g + Y[0]*(rgb[...,0:1]-g) + Y[2]*(rgb[...,2:3]-g)


def gamut(y, chroma):
    """Fit to display RGB at fixed Y along a single chromatic direction."""
    hi = chroma.max(axis=2, keepdims=True)
    lo = -chroma.min(axis=2, keepdims=True)
    gain = np.minimum(1., np.minimum((1-y)/np.maximum(hi,1e-10),
                                    y/np.maximum(lo,1e-10)))
    return np.clip(y + gain*chroma, 0., 1.)


@dataclass(frozen=True)
class Basic:
    ev: int
    shoulder: int
    chroma: int

    @classmethod
    def from_grade(cls, g):
        return cls(g.ev, g.shoulder, g.chroma)


@dataclass(frozen=True)
class Scene:
    """Unbounded linear RGB after the camera and basic exposure controls.

    The trained renderer and the display need different representations of
    over-range light. They are two views of the same scene, never one
    transformed a second time. Both are identical below the shoulder.
    """
    rgb: np.ndarray
    bend: float

    def crop(self, region):
        return Scene(self.rgb[region], self.bend)

    def shoulder(self, peak):
        if not self.bend:
            return np.minimum(peak, 1.)
        width = np.float32(self.bend)
        knee = np.float32(1-self.bend)
        extra = np.maximum(peak-knee, 0)
        return np.minimum(peak,knee) + width*(extra/(width+extra))

    def model_input(self):
        """The original JTL input contract scales all channels by S(max)/max."""
        if not self.bend:
            return np.clip(self.rgb,0,1)
        peak = rgb_max(self.rgb)[...,None]
        if np.max(peak) <= np.float32(1-self.bend):
            return self.rgb
        factor = np.divide(self.shoulder(peak),peak,out=np.ones_like(peak),where=peak>0)
        return np.minimum(self.rgb*factor,1.)

    def display_range(self):
        """Base RGB and the retained fraction of the scene's channel span.

        S maps the two endpoints of [lo, hi]. Interpolate the other channel
        along that line to avoid changing the hue angle. Use the secant of S
        as the gain on the learned RGB displacement. In the linear region it
        is exactly one, regardless of the model's exposure or colour choice.
        """
        if not self.bend:
            return np.clip(self.rgb,0,1), None
        width = np.float32(self.bend)
        knee = np.float32(1-self.bend)
        hi = rgb_max(self.rgb)
        if np.max(hi) <= knee:
            return self.rgb, None
        lo = rgb_min(self.rgb)
        # Stable divided difference of S. Across the knee it is a weighted
        # mean of the linear and compressed spans. Above it the product also
        # gives the derivative at hi == lo, without dividing by chroma.
        gain = np.ones_like(hi)
        high = hi > knee
        upper = width/(width+np.maximum(hi-knee,0))
        lower = width/(width+np.maximum(lo-knee,0))
        both = high & (lo>=knee)
        gain[both] = upper[both]*lower[both]
        cross = high & ~both
        gain[cross] = ((knee-lo[cross])+(hi[cross]-knee)*upper[cross])/(hi[cross]-lo[cross])
        base = self.shoulder(lo)[...,None]+gain[...,None]*(self.rgb-lo[...,None])
        base[~high] = self.rgb[~high]
        return np.clip(base,0,1), np.clip(gain,0,1)


def shoulder_width(basic, scene_referred):
    amount = basic.shoulder/100
    if scene_referred:
        return .20 + .58*amount
    return min(.78, .20*max(0,1-2**(-basic.ev/100)) + .58*amount)


def prepare_scene(rgb, basic, scene_referred, speed=None):
    # The denoiser sees scene light at the requested sampling scale. Never
    # denoise a tone-mapped analysis proxy or compute it from a rendered crop.
    clean = texture.chroma(rgb,basic.chroma,speed)
    scaled = np.maximum(clean,0)
    if basic.ev:
        scaled *= np.float32(2**(basic.ev/100))
    return Scene(scaled, shoulder_width(basic, scene_referred))


def develop(rgb, basic, scene_referred, speed=None):
    return prepare_scene(rgb,basic,scene_referred,speed).display_range()[0]


def automatic(base, model, strength, missing=None, monochrome=False, *, transfer=None):
    """Use the native RGB in the linear interval. Extend the look to white.

    The highlight endpoint is the recovered base on its ray toward white,
    at the higher of the two luminances. Falling model support must never
    pull an already bright prediction toward a darker shoulder. For a
    constant neutral proposal p and increasing base b, the resulting tone
    is p + (1-transfer)*max(b-p,0). No separate saturation operator.
    """
    if not 0 <= strength <= 100:
        raise ValueError('风格强度应为 0–100%')
    if not strength:
        out = base
    elif model is None:
        raise ValueError('Missing look candidate')
    else:
        # An entirely missing measurement has only the reconstructed photo.
        target = model
        if missing is not None and missing.any():
            loss = missing[...,None].astype('f')/np.float32(255)
            target = (1-loss)*model+loss*base
        if transfer is not None:
            compressed = transfer < 1
            if compressed.any():
                # For a large frame only the samples on the shoulder need
                # the display extension. Preserve native codes everywhere else.
                b = base[compressed]
                p = target[compressed]
                by = luminance(b)
                gap = np.maximum(luminance(p)-by,0)
                lift = np.divide(gap,1-by,out=np.zeros_like(gap),where=by<1)
                endpoint = b+lift*(1-b)
                t = transfer[compressed,None]
                target = target.copy()
                target[compressed] = t*p+(1-t)*endpoint
        alpha = np.float32(strength/100)
        out = target if strength==100 else (1-alpha)*base+alpha*target
    if monochrome:
        return np.repeat(luminance(out),3,axis=2)
    return out


def manual(look, g, monochrome=False):
    """Final controls, never a feedback input to a network."""
    out = look
    if g.brightness or g.contrast or g.curves[0]!=darkroom.KNOTS:
        # Run the existing calibrated luminance operators on a neutral axis.
        y = luminance(out)
        neutral = np.repeat(y,3,axis=2)
        tone = darkroom.Grade(brightness=g.brightness,contrast=g.contrast,
                              curves=(g.curves[0],)+darkroom.NEUTRAL[1:])
        mapped = darkroom.apply(neutral,tone)[...,:1].clip(0,1)
        factor = np.divide(mapped,y,out=np.ones_like(mapped),where=y>1e-8)
        out = gamut(mapped,(out-y)*factor)
    if g.curves[1:] != darkroom.NEUTRAL[1:]:
        rgb = darkroom.Grade(curves=(darkroom.KNOTS,)+g.curves[1:])
        out = darkroom.apply(out,rgb).clip(0,1)
    if monochrome or g.saturation <= -100:
        return np.repeat(luminance(out),3,axis=2)
    if g.saturation or g.vibrance:
        y = luminance(out)
        amount = (1+g.vibrance/100*(1-np.ptp(out,axis=2,keepdims=True)))*(1+g.saturation/100)
        out = gamut(y,(out-y)*amount)
    return out
