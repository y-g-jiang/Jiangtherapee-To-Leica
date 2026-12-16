"""Find an input exposure that keeps the photograph's mean display luma."""
from dataclasses import dataclass, replace
import math
import numpy as np

import darkroom
import edge_sampling
import evidence_grid
import pipeline

EDGE = 256
TOLERANCE = .30  # sRGB luma, 8-bit units
LIMIT = 300      # slider units, hundredths of a stop


@dataclass(frozen=True)
class Match:
    ev: int
    target: float
    before: float
    after: float
    trials: int


def luma(codes):
    """Measure the visible, ungrained photograph, never model padding."""
    from engine import fit_edge, LUMA
    small = fit_edge(codes, EDGE)
    return float(np.mean(small,axis=(0,1),dtype=np.float64) @ LUMA / 257.)


def solve(measure, target, budget=7):
    # Bracket the crossing near zero, then interpolate on the actual response.
    # Learned tone curves can turn or plateau. Keep the best measured value.
    points = {}
    def probe(ev):
        value = float(measure(ev))
        if not math.isfinite(value):
            raise ValueError('无法测量照片亮度')
        points[ev] = value-target
    def best():
        return min(points,key=lambda k:(abs(points[k]),abs(k)))
    probe(0)
    while len(points)<budget and abs(points[best()])>TOLERANCE:
        keys = sorted(points)
        pairs = [(l,r) for l,r in zip(keys,keys[1:]) if points[l]*points[r]<0]
        if pairs:
            l,r = min(pairs,key=lambda p:abs(p[0])+abs(p[1]))
            if r-l<=1:break
            ev = round(l-points[l]*(r-l)/(points[r]-points[l]))
            ev = min(r-1,max(l+1,ev))
        else:
            sign = -1 if points[0]>0 else 1
            far = max(keys,key=abs)
            if abs(far)==LIMIT:break
            # Local sRGB slope gives only the first guess, never the answer.
            slope = .30*(target+14)/100
            if far:
                estimated = (points[far]-points[0])/far
                if estimated>.04:slope=estimated
            step = round(abs(points[far])/max(.08,slope))
            step = max(8, min(100,step)) if not far else max(4,abs(far)//3,step)
            ev = sign*min(LIMIT,abs(far)+step)
        probe(ev)
    return best(),points


def match(model,photo,options,settings=darkroom.DEFAULT):
    from engine import codes16, fit_edge
    def cancelled():return options.terminate
    def check():edge_sampling.check(cancelled)
    check()
    photo.require_input(settings)
    original = pipeline.develop(photo.proxy[photo.crop],pipeline.Basic(0,0,0),photo.scene_referred)
    target = luma(codes16(original))
    # Denoise once. Only the input exposure and its highlight shoulder vary.
    default = replace(darkroom.DEFAULT,target=settings.target,
                      strength=settings.strength,chroma=settings.chroma,shoulder=settings.shoulder) if settings.spectral else darkroom.DEFAULT
    zero = pipeline.prepare_scene(photo.proxy,pipeline.Basic.from_grade(default),photo.scene_referred)
    small = fit_edge(zero.rgb[photo.crop],EDGE)
    missing = evidence_grid.preview_evidence(photo.proxy_clipping,small.shape[1::-1])
    # Retain only the zero and best trial for the preview check.
    best = zero_trial = None
    def measure(ev):
        nonlocal best,zero_trial
        check()
        grade = replace(default,ev=ev)
        basic = pipeline.Basic.from_grade(grade)
        scale = np.float32(2**(ev/100))
        frame = pipeline.Scene(zero.rgb*scale,pipeline.shoulder_width(basic,photo.scene_referred))
        controls,signals = model._controls(frame,options) if grade.strength else (None,{})
        check()
        sample = pipeline.Scene(small*scale,frame.bend)
        if grade.strength:
            _,candidate,_,_ = model._render_analysis(photo,sample,controls,signals,options)
        else:
            candidate=np.empty_like(sample.rgb,dtype='uint16')
        model._compose(photo,grade,sample,candidate,candidate,missing,cancelled)
        value = luma(candidate)
        key = (abs(value-target),abs(ev))
        if ev==0:
            zero_trial = frame,controls,signals
        if best is None or key<best[0]:
            best = key,ev,frame,controls,signals
        return value

    choice,points = solve(measure,target,budget=1 if target<.05 else 7)
    # Check the actual preview at the selected EV. It uses the same controls
    # as export but downsamples after rendering, which matters for fine detail.
    verified = {}
    def confirm(ev):
        check()
        grade = replace(default,ev=ev)
        basic = pipeline.Basic.from_grade(grade)
        if ev==0:
            frame,controls,signals = zero_trial
        elif ev==best[1]:
            _,_,frame,controls,signals = best
        else:
            frame = pipeline.Scene(zero.rgb*np.float32(2**(ev/100)),
                                   pipeline.shoulder_width(basic,photo.scene_referred))
            controls,signals = model._controls(frame,options) if grade.strength else (None,{})
        source = frame.crop(photo.crop)
        result = (model._render_analysis(photo,source,controls,signals,options) if grade.strength
                  else (source,np.empty_like(source.rgb,dtype='uint16'),None,{}))
        dest = np.empty_like(result[1])
        model._compose(photo,grade,source,result[1],dest,photo.proxy_clipping,cancelled)
        verified[ev] = luma(dest),frame,result
        return verified[ev][0]
    before = confirm(0)
    if choice:
        confirm(choice)
    for _ in range(2):
        choice = min(verified,key=lambda k:(abs(verified[k][0]-target),abs(k)))
        output = verified[choice][0]
        error = output-target
        if abs(error)<=TOLERANCE or target<.05:break
        other = [k for k in verified if k!=choice]
        slope = .30*(target+14)/100
        if other:
            k = min(other,key=lambda k:abs(k-choice))
            slope = (output-verified[k][0])/(choice-k)
            if slope<=0:break
        delta = round(-error/max(.08,slope))
        ev = max(-LIMIT,min(LIMIT,choice+max(-60,min(60,delta))))
        if ev in verified:break
        confirm(ev)
    choice = min(verified,key=lambda k:(abs(verified[k][0]-target),abs(k)))
    output,frame,result = verified[choice]
    check()
    basic = pipeline.Basic.from_grade(replace(default,ev=choice))
    photo.basic_cache = basic,frame
    if default.strength:
        model._analysis_cache = ((photo.identity,model.profile,basic),result)
    return Match(choice,target,before,output,len(points)+len(verified))
