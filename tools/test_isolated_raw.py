"""Regression guards for the 1.3.2 Vivid path and the two spectral backs."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import capture
import darkroom
import engine
import m9
import m9_spectral as sp
import sensor

def never():
    return False

class IsolatedRaw(unittest.TestCase):
    # Unequal row sums, as in a real *unadapted* camera-to-RGB matrix.
    matrix=np.array([[3.109,-.569,.026],[-.35,1.694,-.709],[-.028,-.472,2.028]],'f')

    def test_fixed_neutral_full_loss_four_sites_and_odd_crop(self):
        rgb=np.full((91,125,3),[1.16,1.22,1.18],'f')
        sites=np.full((46,63,4),255,'u1')
        bounds=np.array([1.25,1.26,1.27,1.26],'f')
        mask=sensor.spectral_recover(rgb,bounds,sites,self.matrix,never)
        self.assertTrue((mask==255).all())
        self.assertTrue(np.all(rgb>=bounds[:3]-1e-6))
        self.assertLess(np.ptp(rgb@self.matrix.T,axis=2).max(),2e-6)
        self.assertGreater(np.ptp(bounds[:3]@self.matrix.T),1)

    def test_measured_colours_unchanged_even_beside_clipping(self):
        for channels in (3,4):
            rgb=np.random.default_rng(123).uniform(.1,.9,(72,86,3)).astype('f')
            before=rgb.copy()
            shape=(72,86,3) if channels==3 else (36,43,4)
            sites=np.zeros(shape,'u1')
            sites[8:24,8:24,0]=255
            if channels==4:
                sites[:,:,1]=255   # one of the two green sites survives
            def proposal(patch,*_):
                patch[:]=[.03,.11,.17]
            with patch.object(capture.highlights,'recover',side_effect=proposal):
                mask=sensor.spectral_recover(rgb,np.ones(3,'f'),sites,self.matrix,never)
            np.testing.assert_array_equal(rgb[mask==0],before[mask==0])
            np.testing.assert_array_equal(rgb[...,1:],before[...,1:])
            self.assertTrue(np.any(rgb[...,0]!=before[...,0]))

    def test_clean_input_and_cancel(self):
        x=np.random.default_rng(217).random((16,34,3),dtype=np.float32)
        args=(x,np.ones(3,'f'),np.zeros_like(x,dtype='u1'),self.matrix)
        before=x.copy()
        with patch.object(capture,'reconstruct',side_effect=AssertionError):
            self.assertIsNone(sensor.spectral_recover(*args,never))
            np.testing.assert_array_equal(x,before)
            with self.assertRaises(InterruptedError):
                sensor.spectral_recover(*args,lambda:True)

    def test_never_meter_or_export_the_other_decode(self):
        data=np.full((384,512,3),.17,'f')
        model=engine.Engine()
        for spectral in (False,True):
            p=engine.Photo(Path('missing.cr3'),(),data,(slice(0,384),slice(0,512)),spectral_raw=spectral)
            grade=darkroom.Grade(target='vivid' if spectral else 'm9')
            for fn in (engine.analysis_scene,model.check_export_source,model.analyze_preview):
                with self.assertRaisesRegex(ValueError,'RAW'):
                    fn(p,grade)
            with self.assertRaisesRegex(ValueError,'RAW'):
                model.auto_exposure(p,grade=grade)
            if not spectral:
                with self.assertRaisesRegex(ValueError,'生动'):
                    m9.camera(p)
                with patch.object(m9,'camera',side_effect=AssertionError):
                    model.analyze_preview(p,darkroom.DEFAULT)

    def test_external_response_for_m10r_is_never_silently_substituted(self):
        with tempfile.TemporaryDirectory() as td,patch.object(sp,'ROOT',Path(td)):
            f=Path(td)/'m9-profiles'/'M10-R.csv'
            f.parent.mkdir()
            data=np.full((32,48,3),.2,'f')
            photo=engine.Photo(Path('x'),(),data,(slice(None),)*2)
            f.write_bytes(b'bad')
            with self.assertRaises(ValueError):
                m9.camera(photo,'m10r')
            # Substitute a known test table to check the parser and relative
            # channel scaling. Never install this synthetic fixture as M10-R.
            f.write_bytes(sp.FACTORY_SSF.read_bytes())
            response,digest=sp.read_ssf(f)
            ctx=m9.camera(photo,'m10r')
            self.assertIn('外部',ctx.label)
            self.assertEqual(ctx.profiles['target'],digest)
            np.testing.assert_array_equal(ctx.lut,sp.table(sp.OBS['D65'],response,split_green=False))

    @unittest.skipUnless(os.getenv('JTL_R7_CR3'),'Set JTL_R7_CR3 to the R7 highlight fixture')
    def test_r7_sky(self):
        from dataclasses import replace
        path=Path(os.environ['JTL_R7_CR3'])
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         '9bf9853a84316362cdbec65f8fdea776ff1dc59ebed8199b239634bf2ba2ee1c')
        model=engine.Engine()
        def count(x):
            h,w=x.shape[:2]
            crop=x[:round(h*800/4640),:round(w*4150/6960)].astype('f')
            r,g,b=(crop/(257 if x.dtype==np.uint16 else 1)).transpose(2,0,1)
            return ((g>180)&(np.minimum(r,b)-g>20)).sum()
        photo=engine.load(path)
        grade=replace(darkroom.DEFAULT,ev=model.auto_exposure(photo).ev)
        scan=model.analyze_preview(photo,grade)
        for edge in engine.PREVIEW_EDGES:
            self.assertLess(count(model.render_preview(photo,scan,edge,never)[2]),5)
        with tempfile.TemporaryDirectory() as td:
            f=engine.export(model,photo,grade,scan[2],Path(td),lambda *_:None,never,output='tiff')
            data=tifffile.memmap(f,mode='r')
            try:
                self.assertLess(count(data),20)
            finally:
                data._mmap.close()
        del photo
        photo=engine.load(path,spectral=True,retain_camera=False)
        for k in ('m9','m10r'):
            for ev in (-100,-200):
                scan=model.analyze_preview(photo,darkroom.Grade(target=k,ev=ev,grain=0))
                self.assertLess(count(model.render_preview(photo,scan,1600,never)[2]),5)
