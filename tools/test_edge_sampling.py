from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import tifffile
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import darkroom
import engine
import edge_sampling as edge
import pipeline


def never():return False


def rgb_phase_rms(codes,period):
    """Fold the interior into RGB phase bins, in equivalent 8-bit levels."""
    rgb = codes.astype(np.float32) / 257
    residual = rgb - cv2.GaussianBlur(rgb,(0,0),period*5/16)
    margin = 2*period
    interior = residual[margin:-margin,margin:-margin]
    h,w = interior.shape[:2]
    phases = interior.reshape(h//period,period,w//period,period,3).mean((0,2))
    phases -= phases.mean((0,1))
    return float(np.sqrt(np.mean(phases**2)))


class EdgeSampling(unittest.TestCase):
    def test_late_atlas_failure_restarts_entire_cpu_render(self):
        image = np.full((256,512,3),0.18,np.float32)
        proxy = np.pad(image, ((64,64),(0,0),(0,0)), mode='edge')
        photo = engine.Photo(Path('reference.tif'), (), proxy, (slice(64,320),slice(0,512)))
        grade = darkroom.Grade(chroma=0,grain=0)
        model = engine.Engine()
        controls = model.export_controls(photo,grade)
        reference = np.empty(image.shape,np.uint16)
        actual = np.empty_like(reference)
        progress = lambda *_: None
        cpu = engine.FullSpeed()
        cpu.gpu = cpu.opencl = False
        cpu.atlas_only = True
        model.tiles(photo,grade,controls,image,True,reference,progress,never,tile=128,speed=cpu)

        partial = engine.FullSpeed()
        partial.gpu = partial.atlas_only = True
        partial.opencl = False
        completed = 0

        def run_atlas(path,inputs):
            nonlocal completed
            if completed == 1:
                np.testing.assert_equal(actual[:128,:128],0)
                partial.failed.add(path)
                return None
            completed += 1
            return np.zeros_like(inputs['source'])

        with patch.object(partial,'run',side_effect=run_atlas) as atlas:
            model.tiles(photo,grade,controls,image,True,actual,progress,never,tile=128,speed=partial)
        self.assertEqual(atlas.call_count,2)
        np.testing.assert_array_equal(actual,reference)

        partial.failed.clear()
        actual.fill(137)
        with patch.object(partial,'run',return_value=None) as first:
            model.tiles(photo,grade,controls,image,True,actual,progress,never,tile=128,speed=partial)
        self.assertEqual(first.call_count,1)
        np.testing.assert_array_equal(actual,reference)

    def test_vivid_graph_is_flat_and_preserves_real_same_period_texture(self):
        model = engine.Engine('vivid')
        for direction,h,w in (('portrait',512,384),('landscape',384,512)):
            with self.subTest(direction=direction):
                session = model.session(direction)
                def render(src):
                    raw, = session.run(['graded_rgb'],{'linear_rgb':engine.nchw(src)})
                    self.assertTrue(np.isfinite(raw).all())
                    return engine.codes16(engine.hwc(raw))
                # Measure the graph itself, before any application processing.
                sky = np.full((h,w,3),[.05,.11,.20],np.float32)
                self.assertLess(rgb_phase_rms(render(sky),16),.05)
                wave = np.cos(2*np.pi*np.arange(w)/16).astype(np.float32)
                bars = np.full_like(sky,.18) + .03*wave[None,:,None]
                result = render(bars)
                # The trained profile produces about nine levels RMS here.
                self.assertGreater(rgb_phase_rms(result,16),7.5)
                signal = result[32:-32,32:-32].mean((0,2))
                self.assertGreater(np.corrcoef(signal,wave[32:-32])[0,1],.98)

    def test_native_agrees_with_portable_path(self):
        if edge.native() is None:
            self.skipTest('Native library unavailable')
        rng=np.random.default_rng(130)
        data=rng.uniform(.09,.12,(85,97,3)).astype('f')
        data[:,41:]+=np.array([.04,.05,.03],'f')
        grid=edge.moments(pipeline.Scene(data,0),(46,40),engine.encode,never)
        args=(data,grid,np.arange(97),np.arange(85),97,85,engine.encode,never)
        uv=rng.uniform(-.1,1.1,(41,31,2)).astype('f')
        native=edge.displacement(*args)
        guides=edge.sample(grid,uv)
        with patch.object(edge,'native',return_value=None):
            np.testing.assert_allclose(native,edge.displacement(*args),atol=.0001)
            np.testing.assert_allclose(guides,edge.sample(grid,uv),atol=.0001)

    def test_sampling_stays_on_the_matching_side(self):
        for contrast in (.15,.8):
            for vertical in (False,True):
                image=np.full((129,213,3),.1,'f')
                image[:,106:]+=contrast
                if vertical:image=image.transpose(1,0,2).copy()
                h,w=image.shape[:2]
                grid=edge.moments(pipeline.Scene(image,0),(w,h),engine.encode,never)
                delta=edge.displacement(image,grid,np.arange(w),np.arange(h),w,h,engine.encode,never)
                normal=delta[:,:,1].T if vertical else delta[:,:,0]
                self.assertLess(normal[:,104].mean(),-.1)
                self.assertGreater(normal[:,107].mean(),.1)
                self.assertLess(abs(normal[:,20]).max(),.01)

    def test_shapes_and_cancellation(self):
        for h,w in ((1,1),(1,65),(47,1)):
            a=np.full((h,w,3),.12,'f')
            grid=edge.moments(pipeline.Scene(a,0),(w,h),engine.encode,never)
            args=(a,grid,np.arange(w),np.arange(h),w,h,engine.encode)
            np.testing.assert_allclose(edge.displacement(*args,never),0,atol=.0001)
            with self.assertRaises(InterruptedError):
                edge.displacement(*args,lambda:True)

    def test_bokeh_twigs_backlight_and_same_colour(self):
        # Transitions spanning one or many pixels, isolated dark twigs against
        # a bright sky, and an almost indistinguishable foreground.
        h,w=171,267
        yy,xx=np.mgrid[:h,:w]
        for blur,delta in ((0,.8),(6,.7),(2,.0001)):
            matte=((xx-130)**2+(yy-120)**2<80**2) | (abs(xx-yy-12)<2)
            alpha=matte.astype('f')
            if blur:
                alpha=cv2.GaussianBlur(alpha,(0,0),blur)
            src=np.full((h,w,3),.95,'f')-alpha[:,:,None]*delta
            src0=src.copy()
            grid=edge.moments(pipeline.Scene(src,0),(w,h),engine.encode,never)
            xy=edge.displacement(src,grid,np.arange(w),np.arange(h),w,h,engine.encode,never)
            self.assertTrue(np.isfinite(xy).all())
            self.assertLess(np.linalg.norm(xy,axis=2).max(),29)
            if delta<.001:self.assertLess(abs(xy).max(),.001)
            np.testing.assert_array_equal(src,src0)

    def test_vivid_preview_export_and_tile_invariance(self):
        source = np.full((768,1024,3),32768,np.uint16)
        grade = darkroom.Grade(chroma=0,grain=0)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory/'flat.tif'
            tifffile.imwrite(path,source,photometric='rgb')
            photo = engine.load(path)
            model = engine.Engine()
            scan = model.analyze_preview(photo,grade)
            fixed = scan[4]['proxy_codes']
            self.assertLess(rgb_phase_rms(fixed,16),.05)
            first = np.empty_like(source)
            second = np.empty_like(source)
            for tile,dest in ((384,first),(277,second)):
                model.tiles(photo,grade,scan[2],source,False,dest,lambda *args:None,never,tile=tile)
            np.testing.assert_array_equal(first,second)
            _,_,view,_ = model.render_preview(photo,scan,1024,never)
            expected = np.rint(first/np.float32(257)).astype(np.uint8)
            np.testing.assert_array_equal(view,expected)
            output = engine.export(model,photo,grade,scan[2],directory,lambda *args:None,never,output='pair')
            tiff = tifffile.imread(output)
            self.assertLess(rgb_phase_rms(tiff,32),.05)
            with Image.open(output.with_suffix('.jpg')) as jpeg:
                self.assertEqual(jpeg.size,(1024,768))
                self.assertTrue(jpeg.info['icc_profile'])
            print('vivid','proxy RGB grid',rgb_phase_rms(fixed,16),'full RGB grid',rgb_phase_rms(tiff,32),flush=True)


if __name__ == '__main__':
    unittest.main()
