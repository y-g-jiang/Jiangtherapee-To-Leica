import tempfile
import sys
import unittest
from pathlib import Path
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import darkroom
import engine
import pipeline


def never():
    return False


class Pipeline(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder/'source.png'
        image = np.random.default_rng(916).integers(0,256,(180,300,3),dtype='uint8')
        Image.fromarray(image).save(self.path)
        self.photo = engine.load(self.path)

    def test_model_bypass_and_manual_finish(self):
        grade = darkroom.Grade(strength=0,grain=0,chroma=0)
        model = engine.Engine()
        with patch.object(model,'session',side_effect=AssertionError('model used at zero strength')):
            scan = model.analyze_preview(self.photo,grade)
            self.assertIsNone(scan[2])
            np.testing.assert_array_equal(scan[4]['proxy_codes'],
                                          engine.codes16(engine.analysis_base(self.photo,grade)[self.photo.crop]))
            edited=model.analyze_preview(self.photo,replace(grade,brightness=35))
            self.assertGreater(edited[1].mean(),scan[1].mean())
            mono=replace(grade,grain=100,saturation=-100)
            path=engine.export(model,self.photo,mono,None,self.folder,lambda *_:None,never,output='tiff')
            self.assertFalse(np.ptp(tifffile.imread(path),axis=2).any())

    def test_manual_controls_do_not_feed_analysis(self):
        model = engine.Engine()
        grade = darkroom.Grade(chroma=0,grain=0)
        scan = model.analyze_preview(self.photo,grade)
        with patch.object(model,'session',side_effect=AssertionError('unexpected repeat inference')):
            for strength in (0,25,50,75,100):
                g = replace(grade,strength=strength,contrast=18,vibrance=15,
                            brightness=-5,saturation=-100,grain=55)
                result=model.analyze_preview(self.photo,g)
                self.assertFalse(np.ptp(result[4]['proxy_codes'],axis=2).any())
                if strength:
                    self.assertIs(scan[2],result[2])
            np.testing.assert_array_equal(model.analyze_preview(self.photo,grade)[1],scan[1])
        self.assertIsNot(model.analyze_preview(self.photo,replace(grade,ev=16))[2],scan[2])

    def test_jpeg_from_proof_keeps_source_and_respects_quality(self):
        import io
        from PIL import JpegImagePlugin
        model=engine.Engine()
        grade=darkroom.Grade(strength=0)
        proof=engine.export_preview(model,self.photo,grade,None,256,self.folder,lambda *_:None,never)
        self.addCleanup(proof.close)
        initial=proof.tiff.read_bytes()
        def save(**options):
            return engine.export(model,self.photo,grade,None,self.folder,lambda *_:None,never,preview=proof,**options)
        filenames=set()
        for quality in (90,1,73,100):
            path=save() if quality==90 else save(jpeg_quality=quality)
            self.assertEqual(path.suffix,'.jpg')
            self.assertNotIn(path,filenames);filenames.add(path)
            self.assertFalse(path.with_suffix('.tif').exists())
            with Image.open(path) as im,io.BytesIO() as buf:
                Image.new('RGB',(8,8)).save(buf,'JPEG',quality=quality,subsampling=0);buf.seek(0)
                with Image.open(buf) as ref:self.assertEqual(im.quantization,ref.quantization)
                self.assertEqual(JpegImagePlugin.get_sampling(im),0)
                self.assertEqual(im.info['icc_profile'],proof.profile)
        for bad in (0,101,-1,3.5):
            with self.assertRaises(ValueError):save(jpeg_quality=bad)
        with self.assertRaises(ValueError):save(output='other')
        self.assertEqual(initial,proof.tiff.read_bytes())
        single=save(output='tiff')
        self.assertEqual(single.read_bytes(),initial)
        self.assertEqual(set(self.folder.glob('*.jpg')),filenames)

    def test_frozen_proof_and_changed_source(self):
        model=engine.Engine()
        grade=darkroom.Grade(strength=0)
        proof=engine.export_preview(model,self.photo,grade,None,256,self.folder,lambda *_:None,never)
        try:
            def save(g):
                return engine.export(model,self.photo,g,None,self.folder,lambda *_:None,never,preview=proof,output='tiff')
            with self.assertRaises(ValueError):save(replace(grade,ev=1))
            path=save(grade)
            self.assertEqual(proof.tiff.read_bytes(),path.read_bytes())
            self.path.touch()
            self.path.write_bytes(b'changed')
            with self.assertRaises(ValueError):save(grade)
        finally:
            proof.close()
        self.assertFalse(proof.tiff.exists())

    def test_automatic_mix_endpoints_and_monochrome(self):
        base=np.full((8,8,3),[.6,.4,.35],'f')
        look=np.full_like(base,[.4,.45,.66])
        np.testing.assert_array_equal(pipeline.automatic(base,None,0),base)
        full=pipeline.automatic(base,look,100)
        # A trusted model may deliberately change both hue and luminance.
        np.testing.assert_array_equal(full,look)
        for s in (0,25,50,75,100):
            result=pipeline.automatic(base,look,s)
            np.testing.assert_allclose(result,base+(full-base)*(s/100),atol=1e-7)
            gray=pipeline.manual(result,darkroom.DEFAULT,True)
            self.assertFalse(np.ptp(gray,axis=2).any())


if __name__=='__main__':
    unittest.main()
