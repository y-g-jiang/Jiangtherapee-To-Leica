from pathlib import Path
from unittest.mock import patch
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import darkroom
import engine
import m9_grain
import texture


class FastPath(unittest.TestCase):
    def test_joint_chroma_luma_edges_and_constant(self):
        rng=np.random.default_rng(19)
        a=np.full((409,192,3),.20,'f')
        a[:,96:]=[.7,.21,.09]
        a[...,::2]+=rng.normal(0,.009,(409,192,2))
        self.assertIs(texture.chroma(a,0),a)
        b=texture.chroma(a,30)
        self.assertLess(np.abs((engine.encode(b)-engine.encode(a))@engine.LUMA).max(),1e-5)
        self.assertLess((b[:,:95,0]-b[:,:95,2]).std(),.006)
        self.assertTrue((b[:,95,0]<.28).all() and (b[:,96,0]>.60).all())
        for y in (192,384):
            np.testing.assert_allclose(b[y-1:y+1],texture.chroma(a[y-5:y+5],30)[4:6],atol=1.e-6)
        for shape in ((1,4,3),(256,1,3),(2,2,3)):
            flat=np.full(shape,.24,'f')
            np.testing.assert_array_equal(texture.chroma(flat,65),flat)

    def test_grain_order(self):
        a=np.random.default_rng(17).integers(0,65536,(831,986,3),dtype='uint16')
        def grain(n):
            with patch('m9_grain.os.cpu_count',return_value=n):
                return np.concatenate(tuple(m9_grain.strips(a,800,1.,73129)))
        np.testing.assert_array_equal(grain(1),grain(24))

    def test_gpu_padded_portrait_and_odd_tiles(self):
        m=engine.Engine()
        speed=engine.FullSpeed()
        gpu=m.accelerator(speed)
        if gpu is None:
            self.skipTest(m.compute_error or 'no OpenCL GPU')
        x=np.random.default_rng(44).uniform(.04,.25,(401,213,3)).astype('f')
        x[61:244,105:]=[.45,.28,.21]
        x[10:22,55:120]=1.4
        proxy=np.pad(x,((55,56),(85,86),(0,0)),mode='edge')
        p=engine.Photo(Path('test'),(),proxy,(slice(55,456),slice(85,298)),scene_referred=True)
        grade=darkroom.Grade(shoulder=8,grain=0)
        controls=m.export_controls(p,grade)
        def render(size,backend):
            dst=np.empty(x.shape,'uint16')
            m.tiles(p,grade,controls,x,True,dst,lambda *_:None,lambda:False,tile=size,speed=backend)
            return dst
        ref=render(256,None)
        a=render(149,speed)
        b=render(192,speed)
        self.assertIsNone(m.compute_error)
        self.assertGreater(gpu.tiles,4)
        self.assertGreater(gpu.filtered,0)
        np.testing.assert_array_equal(a,b)
        delta=np.abs(a.astype('i')-ref)/257
        self.assertLess(delta.mean(),.015)
        self.assertLess(np.quantile(delta,.999),.10)
        # Simulate a device failure after a successful tile, without DirectML.
        speed.gpu=False
        real=gpu.render
        def fail(*args):
            if fail.used:raise RuntimeError('device lost')
            fail.used=True
            return np.zeros_like(real(*args))
        fail.used=False
        with patch.object(gpu,'render',side_effect=fail):
            retry=render(192,speed)
        self.assertEqual(m.compute_error,'device lost')
        self.assertLess(np.abs(retry.astype('i')-ref).mean()/257,.015)

    def test_restart_filter_on_failure(self):
        m=engine.Engine()
        speed=engine.FullSpeed()
        speed.opencl=True
        class Bad:
            calls=0
            def chroma(self,src,amount):
                self.calls+=1
                if self.calls==1:return np.zeros_like(src)
                raise RuntimeError('chroma device lost')
        m.compute=Bad()
        x=np.random.default_rng(31).uniform(.02,.23,(384,512,3)).astype('f')
        p=engine.Photo(Path('test'),(),x,(slice(0,384),slice(0,512)))
        def render(s):
            out=np.empty(x.shape,'uint16')
            m.tiles(p,darkroom.Grade(strength=0),None,x,True,out,lambda *_:None,lambda:False,speed=s)
            return out
        np.testing.assert_array_equal(render(speed),render(None))
        self.assertEqual(m.compute_error,'chroma device lost')
