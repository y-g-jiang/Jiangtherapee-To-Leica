from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import auto_exposure as ae
import darkroom
import engine
import pipeline
from tools import prepare_vivid


class ExposureTests(unittest.TestCase):
    def test_both_directions_plateau_and_bounds(self):
        for expected in (-139,-6,0,18,193):
            ev,probes=ae.solve(lambda x:125+.48*(x-expected),125)
            self.assertEqual(ev,expected)
            self.assertLessEqual(len(probes),7)
        self.assertEqual(ae.solve(lambda x:230,100)[0],0)
        self.assertEqual(ae.solve(lambda x:40+.1*x,200)[0],300)
        self.assertEqual(ae.solve(lambda x:200+.1*x,40)[0],-300)
        with self.assertRaises(ValueError):ae.solve(lambda x:float('nan'),80)

    def test_control_graph_matches_four_phase(self):
        m=engine.Engine()
        for direction,shape in [('landscape',(384,512,3)),('portrait',(512,384,3))]:
            inp={'linear_rgb':engine.nchw(np.random.default_rng(27).random(shape,dtype=np.float32))}
            names=['fine','prior','grid1','grid2']+engine.SIGNALS
            orig=m.session(direction).run(names,inp)
            alt=m.session(direction,controls_only=True).run(names,inp)
            for a,b in zip(orig,alt):
                np.testing.assert_allclose(a,b,rtol=1.e-4,atol=2.e-4)
            data=(m.folder/(direction+'.onnx')).read_bytes()
            self.assertEqual(prepare_vivid.controls_only(data),(m.folder/(direction+'_control.onnx')).read_bytes())

    def test_real_match_visible_crop_and_reuse(self):
        m=engine.Engine()
        a=np.full((384,512,3),.18,'f')
        crop=(slice(44,340),slice(0,512))
        a[:44]=1
        a[340:]=1
        p=engine.Photo(Path('x'),(),a,crop)
        opts=engine.ort.RunOptions()
        with patch.object(m,'_render_analysis',wraps=m._render_analysis) as render:
            match=m.auto_exposure(p,opts)
            self.assertEqual(max(render.call_args_list[0].args[1].rgb.shape[:2]),256)
        self.assertLess(match.ev,0)
        self.assertLess(abs(match.target-117.65),.02)
        self.assertLess(abs(match.after-match.target),.8)
        grade=replace(darkroom.DEFAULT,ev=match.ev)
        with patch.object(m,'_controls',side_effect=AssertionError('recomputed controls')):
            scan=m.analyze_preview(p,grade,opts)
            self.assertAlmostEqual(ae.luma(scan[4]['proxy_codes']),match.after,places=5)
            self.assertIs(scan[2],m.export_controls(p,grade))
        opts.terminate=True
        with self.assertRaises(InterruptedError):m.auto_exposure(p,opts)

    def test_sparse_highlights_and_missing_channels(self):
        rng=np.random.default_rng(12)
        photo=engine.Photo(Path('x'),(),np.ones((384,512,3),'f'),(slice(0,384),slice(0,512)))
        m=engine.Engine()
        frame=pipeline.Scene(rng.uniform(0,.91,(321,150,3)).astype('f'),.2)
        frame.rgb[12:20]=1.5
        lost=rng.integers(0,256,(321,150),dtype='u1')
        lost[lost<240]=0
        c=rng.integers(0,65536,frame.rgb.shape,dtype='u2')
        base,transfer=frame.display_range()
        ref=engine.codes16(pipeline.automatic(base,engine.decode(c.astype('f')/65535),100,lost,transfer=transfer))
        for inplace in (True,False):
            dest=c.copy() if inplace else np.empty_like(c)
            inp=dest if inplace else c
            auto=m._compose(photo,darkroom.DEFAULT,frame,inp,dest,lost,lambda:False,inspect=True)
            np.testing.assert_array_equal(dest,ref)
            np.testing.assert_array_equal(auto,ref)
