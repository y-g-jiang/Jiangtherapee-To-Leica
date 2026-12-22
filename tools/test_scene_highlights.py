import hashlib
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import evidence_grid as boundary
import capture
import pipeline
import darkroom
from unittest.mock import patch
from types import SimpleNamespace
import sensor


class SceneHighlights(unittest.TestCase):
    def test_reference_is_not_automatically_a_ceiling(self):
        pat=np.array([[0,1],[3,2]])
        raw=SimpleNamespace(black_level_per_channel=[512]*4,white_level=16383,
                            camera_white_level_per_channel=[13036]*4)
        plane=np.full((120,120),10000,'u2')
        plane[0,0]=16383
        cal=capture.Calibration.resolve(raw,plane,pat)
        np.testing.assert_array_equal(cal.ceiling,[13036]*4)
        plane[:60,:60]=16383
        cal=capture.Calibration.resolve(raw,plane,pat)
        np.testing.assert_array_equal(cal.reference,[13036]*4)
        np.testing.assert_array_equal(cal.ceiling,[16383]*4)
        plane[60:,60:]=13037
        evidence=cal.evidence(plane,pat,0,0,120,120,lambda:False)
        self.assertTrue((evidence[:30,:30]==255).all())
        self.assertFalse(evidence[30:,30:].any())

    def test_four_sites_odd_crop_and_two_green_anchors(self):
        pat=np.array([[2,3],[1,0]])
        black=np.array([130,199,350,82],'f')
        white=np.array([4200,7440,8800,3200],'f')
        idx=np.tile(pat,(10,13))
        plane=white[idx].astype('u2')
        plane[0::2,1::2]=int(black[3])
        cal=capture.Calibration(black,white,white,16383)
        cells=cal.evidence(plane,pat,1,3,19,23,lambda:False)
        self.assertEqual(cells.shape,(10,12,4))
        self.assertTrue((capture.channel_loss(cells)==[255,0,255]).all())

    def test_full_loss_requires_no_colour_guess(self):
        camera=np.broadcast_to(np.array([2.1,1.,2.06],'f'),(425,64,3)).copy()
        evidence=np.full((213,32,4),255,'u1')
        mask=capture.reconstruct(camera,np.array([2.3,1.,2.05],'f'),evidence,lambda:False)
        self.assertTrue((mask==255).all())
        self.assertLess(np.ptp(camera,axis=2).max(),1e-6)
        np.testing.assert_allclose(camera,2.3,atol=1e-6)
        wrong=np.full_like(camera,7.)
        capture.reconstruct(wrong,np.array([2.3,1.,2.05],'f'),evidence,lambda:False)
        np.testing.assert_array_equal(wrong,camera)
        for exposure in (-200,0,100):
            base=pipeline.develop(camera,pipeline.Basic(exposure,0,0),True)
            dyed=np.broadcast_to(np.array([1,.5,.92],'f'),camera.shape)
            final=pipeline.automatic(base,dyed,100,mask)
            self.assertLess(np.ptp(final,axis=2).max(),1e-6)

    def test_partial_loss_preserves_measured_channels_and_warmth(self):
        rgb=np.full((512,64,3),[.82,.4,.21],'f')
        before=rgb.copy()
        evidence=np.zeros_like(rgb,dtype='u1')
        evidence[16:-16,:,1]=255
        def solver(camera,*args):camera[:]=[.01,.55,.95]
        with patch.object(capture.highlights,'recover',side_effect=solver):
            mask=capture.reconstruct(rgb,np.ones(3,'f'),evidence,lambda:False)
        np.testing.assert_array_equal(rgb[evidence==0],before[evidence==0])
        self.assertTrue((rgb[16:-16,:,1]==np.float32(.55)).all())
        candidate=np.full_like(rgb,[.9,.32,.88])
        look=pipeline.automatic(rgb,candidate,100,mask)
        np.testing.assert_array_equal(look[:16],candidate[:16])
        np.testing.assert_array_equal(look[16:-16],rgb[16:-16])
        np.testing.assert_array_equal(look[-16:],candidate[-16:])

    def test_neutral_knee_is_monotone_and_raster_has_no_default_knee(self):
        ramp=np.linspace(0,8,8001,dtype='f')[:,None,None].repeat(3,axis=2)
        for shoulder in (0,50,100):
            result=pipeline.develop(ramp,pipeline.Basic(0,shoulder,0),True)
            self.assertTrue(np.all(np.diff(result[:,0,0])>0))
            self.assertTrue(0<=result.min()<result.max()<=1)
        np.testing.assert_array_equal(ramp[:1001],pipeline.develop(ramp[:1001],pipeline.Basic(0,0,0),False))
        colorful=np.array([[[1.9,.3,.04],[.04,.2,1.9]]],'f')
        base=pipeline.develop(colorful,pipeline.Basic(0,0,0),True)
        self.assertTrue((np.ptp(base,axis=2)>.5).all())

    def test_evidence_resampling_has_no_tile_boundaries(self):
        cells=np.random.default_rng(19).integers(0,256,(33,50),dtype=np.uint8)
        whole=boundary.tile_evidence(cells,101,67,0,0,101,67)
        for left,top,right,bottom in [(0,0,23,17),(23,17,87,58),(87,58,101,67)]:
            region=boundary.tile_evidence(cells,101,67,left,top,right,bottom);np.testing.assert_array_equal(whole[top:bottom,left:right],region)

    @unittest.skipUnless(os.getenv('JTL_WINDOW_DNG'),'Set JTL_WINDOW_DNG to the issue #1 fixture')
    def test_issue_one_real_raw_preview_and_export(self):
        import darkroom
        import engine
        import tifffile
        from PIL import Image
        path=Path(os.environ['JTL_WINDOW_DNG']);self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),'65cbfbab6c99548c399ee8412777d38756974bff2ccdec26c5a4342d24839348')
        photo=engine.load(path);self.assertEqual(photo.method,'BayerNet')
        def check(image,scale):
            height,width=image.shape[:2];sky=image[round(height*.15):round(height*.33),round(width*.32):round(width*.385)].astype('f')/scale
            med=np.median(sky,axis=(0,1));self.assertLess(np.ptp(med),3);self.assertGreater(np.min(med),244)
            self.assertLess(np.quantile(np.ptp(sky,axis=2),.95),16)
        model=engine.Engine();scan=model.analyze_preview(photo,darkroom.DEFAULT)
        for edge in engine.PREVIEW_EDGES:
            _,_,rendered,source=model.render_preview(photo,scan,edge,lambda:False);check(source,1);check(rendered,1)
        with tempfile.TemporaryDirectory() as folder:
            output=engine.export(model,photo,darkroom.DEFAULT,scan[2],Path(folder),lambda *counts:None,lambda:False,output='pair',jpeg_quality=100)
            data=tifffile.memmap(output,mode='r');self.assertEqual(data.shape,(6128,8176,3));check(data,257);del data
            with Image.open(output.with_suffix('.jpg')) as companion:check(np.asarray(companion),1)


if __name__=='__main__':unittest.main()
