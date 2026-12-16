"""Regression tests for the trained look and the high-end display mapping."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import darkroom
import engine
import pipeline
import texture


class RenderingContract(unittest.TestCase):
    def test_pure_gains_preserve_linear_rgb_ratios(self):
        swatches = np.array([[[.07,.048,.01],[.01,.04,.12],[.04]*3,[.02,.06,.05]]],'f')
        for scale in (.5,1.,1.5,2.,2.5,3.,4.,6.):
            goal = swatches*scale
            for loss in (None,np.zeros(swatches.shape[:2],dtype='u1')):
                result = pipeline.automatic(swatches,goal,100,loss)
                np.testing.assert_array_equal(result,goal)
                np.testing.assert_allclose(result/result.sum(-1,keepdims=True),
                                           swatches/swatches.sum(-1,keepdims=True),atol=1e-7)

    def test_highlight_curve_endpoints_and_secant(self):
        rng=np.random.default_rng(733)
        rgb=rng.uniform(0,6,(173,123,3)).astype('f')
        rgb[:10]=np.linspace(.0,1.1,123,dtype='f')[None,:,None]
        for width in (.20,.50,.78):
            s=pipeline.Scene(rgb,width)
            base,span=s.display_range()
            np.testing.assert_allclose(base.max(-1),s.shoulder(rgb.max(-1)),atol=3e-7)
            np.testing.assert_allclose(base.min(-1),s.shoulder(rgb.min(-1)),atol=3e-7)
            np.testing.assert_allclose(np.diff(base,axis=2),np.diff(rgb,axis=2)*span[...,None],atol=4e-7)
            self.assertTrue(((span>=0)&(span<=1)).all())
            lo=rgb.max(-1)<=1-width
            np.testing.assert_array_equal(base[lo],rgb[lo])
            np.testing.assert_array_equal(span[lo],1)
            np.testing.assert_array_equal(s.model_input()[lo],rgb[lo])

    def test_white_extension_does_not_darken_bright_predictions(self):
        ramp=np.repeat(np.linspace(0,8,32768,dtype='f')[None,:,None],3,axis=2)
        for width in (.20,.50,.78):
            base,span=pipeline.Scene(ramp,width).display_range()
            for target in (.15,.47,.8,.95,.998,1.):
                rgb=pipeline.automatic(base,np.full_like(base,target),100,transfer=span)
                expected=target+(1-span)*np.maximum(base[...,0]-target,0)
                np.testing.assert_allclose(rgb[...,0],expected,atol=3e-7)
                np.testing.assert_array_equal(np.ptp(rgb,axis=2),0)
                self.assertGreaterEqual(float(np.diff(rgb[...,0],axis=1).min()),-3e-7)

    def test_complete_loss_keeps_reconstruction_for_any_model(self):
        rng=np.random.default_rng(42)
        pixels=rng.uniform(0,4,(160,119,3)).astype('f')
        base,span=pipeline.Scene(pixels,.20).display_range()
        cand=rng.random(base.shape,dtype='f')
        lost=np.full(base.shape[:2],255,'u1')
        actual=pipeline.automatic(base,cand,100,lost,transfer=span)
        np.testing.assert_allclose(actual,base,atol=1e-7)
        np.testing.assert_array_equal(pipeline.automatic(base,None,0,lost,transfer=span),base)
        self.assertFalse(np.ptp(pipeline.automatic(base,cand,100,lost,True,transfer=span),axis=2).any())

    def test_analysis_input_matches_original_peak_shoulder(self):
        src = np.random.default_rng(11).uniform(.02,2.4,(384,512,3)).astype('f')
        photo=engine.Photo(Path('mock.cr3'),(),src,(slice(0,384),slice(0,512)),
                           preview_master=np.zeros((1200,1600,3),'f'),scene_referred=True)
        # Independent 1.0.5 reference. The master intentionally disagrees.
        rgb=texture.chroma(src,darkroom.DEFAULT.chroma)
        peak=rgb.max(axis=-1)
        over=np.maximum(peak-.8,0)
        top=np.minimum(peak,.8)+.2*(over/(.2+over))
        expected=np.minimum(rgb*(top/peak)[...,None],1)
        actual=engine.analysis_scene(photo,darkroom.DEFAULT).model_input()
        np.testing.assert_array_equal(expected,actual)

    def test_proxy_and_tiled_render_share_edge_sampling(self):
        src=np.broadcast_to(np.linspace(0,1,512,dtype='f')[None,:,None],(384,512,3)).copy()
        for i,c in enumerate([[1,.18,.7],[1,.02,.03],[.08,1,.12],[.03,.09,1],
                              [1,.7,.2],[.06,.85,1],[1,.55,.81]]):
            for j,width in enumerate([1,2,4,8,16,32]):
                x=28+77*j
                src[16+48*i:54+48*i,x:x+width]=c
        photo=engine.Photo(Path('bars.tif'),(),src,(slice(0,384),slice(0,512)))
        grade=darkroom.Grade(chroma=0,grain=0)
        m=engine.Engine()
        with patch.object(m,'session',wraps=m.session) as calls:
            scan=m.analyze_preview(photo,grade)
            self.assertEqual([c.args[0] for c in calls.call_args_list],['landscape','tile'])
            m.analyze_preview(photo,darkroom.Grade(chroma=0,brightness=11))
            self.assertEqual(calls.call_count,2)
        native=np.empty(src.shape,'uint16')
        m.tiles(photo,grade,scan[2],src,True,native,lambda *_:None,lambda:False,tile=192)
        np.testing.assert_array_equal(scan[4]['proxy_codes'],native)
        np.testing.assert_array_equal(scan[4]['auto_codes'],native)

    def test_native_tile_color_is_not_overwritten_by_composition(self):
        b=np.random.default_rng(8).uniform(.001,.25,(384,512,3)).astype('f')
        photo=engine.Photo(Path('unclipped.cr3'),(),b,(slice(0,384),slice(0,512)),scene_referred=True)
        g=darkroom.Grade(chroma=0,grain=0)
        model=engine.Engine()
        frame=pipeline.prepare_scene(b,pipeline.Basic.from_grade(g),True)
        pred=np.empty(b.shape,'u2')
        model._candidate(photo,model.export_controls(photo,g),frame,pred,lambda *_:None,
                         lambda:False,192,None,None,None)
        final=np.empty_like(pred)
        model._compose(photo,g,frame,pred,final,None,lambda:False)
        np.testing.assert_array_equal(pred,final)


if __name__=='__main__':
    unittest.main()
