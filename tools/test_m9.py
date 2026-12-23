import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import darkroom
import engine
import m9
import m9_spectral as sp
import pipeline


class M9(unittest.TestCase):
    def test_integral_and_neutral_knots(self):
        d=sp.OBS
        x=sp.d65_grid()
        self.assertEqual(x.shape,(18721,81))
        self.assertGreaterEqual(x.min(),0)
        recovered=x@sp.normalize(d['srgb']*d['D65'][:,None])
        np.testing.assert_allclose(recovered,sp.loci(sp.N)[2],atol=5e-6)
        target,digest=sp.factory_ssf()
        self.assertEqual(digest,sp.FACTORY_SHA256)
        # Independent path from the original digitised QE, no DNG white constraints.
        raw=np.loadtxt(sp.ASSETS/'kaf18500.csv',delimiter=',',skiprows=1)
        energy=raw[:,1:4]*raw[:,:1]
        energy/=energy.max()
        reference=np.column_stack([np.interp(sp.NM,raw[:,0],column) for column in energy.T])
        np.testing.assert_allclose(target,reference,rtol=0,atol=2e-7)
        for name in ('A','D65'):
            expected=d[name]@reference
            expected/=expected[1]
            light=d[name]
            obs=light@target
            np.testing.assert_allclose(obs/obs[1],expected,atol=5e-6)
            table=sp.table(light,target)
            y,x,rgb=sp.loci(sp.N)
            np.testing.assert_allclose(table[y,x,:3],sp.d65_grid()@(light[:,None]*target/obs[1]),atol=5e-7)
            vals=np.arange(0,2048,2,dtype='f').reshape(32,32,1)/500
            np.testing.assert_allclose(sp.sample(np.repeat(vals,3,axis=2),table),vals*expected,atol=2e-6)

    def test_ssf_validation(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'camera.csv'
            header='wavelength_nm,red,green,blue\n'
            for text in [header+'380,1,1,1\n780,2,2,2',header+'380,nan,1,2',header+'300,-1,5,10','wrong']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    sp.read_ssf(path)
            table,digest=sp.factory_ssf()
            self.assertEqual(len(digest),64)
            self.assertTrue(np.isfinite(table).all())

    def test_factory_default_and_integrity(self):
        with tempfile.TemporaryDirectory() as td,patch.object(sp,'ROOT',Path(td)):
            rgb=np.full((64,80,3),.25,'f')
            photo=engine.Photo(Path('x'),(),rgb,(slice(None),slice(None)))
            cam=m9.camera(photo)
            self.assertEqual(cam.profiles,{'target':sp.m9_response()[1]})
            self.assertNotEqual(cam.profiles['target'],sp.FACTORY_SHA256)
            self.assertIn('KAF-18500',cam.label)
            white=sp.OBS['D65']@sp.m9_response()[0]
            np.testing.assert_allclose(cam.response(rgb)[0,0],.25*white/white[1],atol=2e-7)
            altered=Path(td)/'wrong.csv'
            altered.write_bytes(sp.FACTORY_SSF.read_bytes()+b'\n')
            with patch.object(sp,'FACTORY_SSF',altered),self.assertRaisesRegex(ValueError,'KAF-18500'):
                sp.factory_ssf()

    def test_m9_body_basis_and_gray_ramp(self):
        # Independent D65 ColorMatrix2 from M9 DNG, not per-shot WB.
        cm=np.array([[6260,-1019,-470],[-3730,11450,1930],[-1409,2950,6210]])/10000
        ref=cm @ (sp.OBS['D65'] @ sp.OBS['xyz'])
        sensor,_=sp.factory_ssf()
        body,_=sp.m9_response()
        white=sp.OBS['D65'] @ body
        np.testing.assert_allclose(white/white[1],ref/ref[1],atol=1e-8)
        np.testing.assert_allclose(body[:,1],sensor[:,1],atol=1e-12)
        np.testing.assert_allclose(body,sensor*(body.sum(0)/sensor.sum(0)),atol=1e-12)
        with tempfile.TemporaryDirectory() as td,patch.object(sp,'ROOT',Path(td)):
            for gray in (.025,.04,.08,.11,.18,.27,.36,.6,.8):
                rgb=np.full((45,64,3),gray,'f')
                p=engine.Photo(Path('x'),(),rgb,(slice(None),)*2)
                cam=m9.camera(p)
                color=engine.display(m9.develop(cam.response(rgb),cam.auto))[0,0].astype(int)
                self.assertLessEqual(abs(color[1]-(color[0]+color[2])/2),2)
                if gray==.18:
                    self.assertEqual(cam.auto,(36873,16384,19720))
                    self.assertEqual(color.tolist(),[149,150,151])
                    ctrl=bytearray(37)
                    ctrl[9]=4
                    ctrl[33:35]=cam.brightness.to_bytes(2,'little',signed=True)
                    gains,trace=m9.awb.solve(ctrl,m9.CAL,cam.samples)
                    self.assertEqual(gains,cam.auto)
                    self.assertEqual(m9.awb.h(trace,0x110,14)[8],600)

    def test_target_only(self):
        with tempfile.TemporaryDirectory() as folder,patch.object(sp,'ROOT',Path(folder)):
            root=Path(folder)/'m9-profiles'
            (root/'sources').mkdir(parents=True)
            (root/'sources'/'LEICA_M9.csv').write_bytes(b'invalid')
            table=(sp.ASSETS/'m9_estimate.csv').read_bytes()
            (root/'M9.csv').write_bytes(table)
            rgb=np.full((64,80,3),.25,'f')
            a=engine.Photo(Path('not-a-file.DNG'),(),rgb,(slice(None),slice(None)),
                           method='BayerNet',scene_referred=True,iso=50,
                           record={'camera_wb':(20,1,.1),'wb_to_working':np.nan})
            b=replace(a,path=Path('x.cr3'),record={},iso=12800)
            self.assertEqual(m9.camera(a).profiles,{'target':sp.read_ssf(root/'M9.csv')[1]})
            external=sp.read_ssf(root/'M9.csv')[0]
            np.testing.assert_array_equal(m9.camera(a).lut,sp.table(sp.OBS['D65'],external))
            for k in ('m9','m10r'):
                self.assertEqual(m9.camera(a,k).auto,m9.camera(b,k).auto)
                self.assertEqual(m9.camera(a,k).samples,m9.camera(b,k).samples)
                self.assertIs(m9.camera(a,k),m9.camera(a,k))
                self.assertFalse(hasattr(m9.camera(a,k),'gains'))
            with self.assertRaises(TypeError):
                darkroom.Grade(m9_wb=-2)

    def test_m10r_firmware_endpoints(self):
        import m10r
        # Independent Q12 values from 40.26.35.51 B2Y_CC0_CA9_CM.bin.
        matrices=np.array([[[2918,-1024,-178],[-2350,6358,1473],[-449,1197,3172]],
                           [[1998,-527,-199],[-2392,5612,904],[-739,1380,2151]]])/4096
        sf,digest=m10r.response()
        self.assertNotEqual(digest,m10r.SSF_SHA)
        self.assertTrue(np.isfinite(sf).all() and np.all(sf>=0))
        self.assertFalse(sf[(sp.NM<400)|(sp.NM>700)].any())
        np.testing.assert_array_equal(m10r.temps,[2850,6807])
        np.testing.assert_array_equal(m10r.M,matrices)
        np.testing.assert_allclose(m10r.interpolate(2/(1/2850+1/6807)),matrices.mean(0),atol=1e-12,rtol=0)
        for k,cm in zip([2850,6807],matrices):
            light=sp.illumination(k)
            ref=cm@(light@sp.OBS['xyz'])
            actual=light@sf
            np.testing.assert_allclose(actual/actual[1],ref/ref[1],atol=1e-10,rtol=0)
        # Unknown per-channel scales of the prior cannot move the result.
        np.testing.assert_allclose(m10r.firmware_response(sf*[.8,2.,1.5]),sf,atol=1e-10,rtol=0)
        with self.assertRaises(ValueError):
            m10r.firmware_response(sf*[0.,1.,1.])

    def test_m10r_response_shared_by_meter_and_development(self):
        import m10r
        with tempfile.TemporaryDirectory() as td,patch.object(sp,'ROOT',Path(td)):
            rgb=np.full((64,80,3),.18,'f')
            p=engine.Photo(Path('x'),(),rgb,(slice(None),)*2)
            cam=m9.camera(p,'m10r')
            self.assertEqual(cam.profiles['target'],m10r.response()[1])
            signal=cam.response(rgb)
            self.assertEqual(m10r.statistics(signal).tobytes(),cam.samples)
            self.assertEqual(cam.auto,(949,256,374))
            result=engine.display(m10r.develop(signal,cam.auto,cam.matrices))
            np.testing.assert_array_equal(result[0,0],[165,166,170])
            path=Path(td)/'m9-profiles'/'M10-R.csv'
            path.parent.mkdir()
            path.write_bytes(sp.FACTORY_SSF.read_bytes())
            ext=m9.camera(replace(p,record={}),'m10r')
            sf,digest=sp.read_ssf(path)
            self.assertEqual(ext.profiles['target'],digest)
            np.testing.assert_array_equal(ext.lut,sp.table(sp.OBS['D65'],sf,split_green=False))

    def test_target_meter_firmware_vectors(self):
        import m10r
        for k,profile in (('m9',sp.m9_response),('m10r',m10r.response)):
            sf=profile()[0]
            gains=[]
            for light in ('D65','A'):
                v=sp.OBS[light]@sf
                rgb=np.tile((.18*v/v[1]).astype('f'),(192,260,1))
                gains.append(m9.estimate(rgb,k)[0])
            if k=='m10r':
                # Independent CA9 replay with fixed PB reference body.
                self.assertEqual(gains,[(949,256,374),(564,256,574)])
                self.assertEqual(m10r.auto(np.full((64,64,3),1000,'<u2'),1536),(923,256,376))
                for light,expected in zip(('D65','A'),gains):
                    v=sp.OBS[light]@sf
                    rgb=np.tile((.4*v/v[1]).astype('f'),(192,260,1))
                    self.assertEqual(m9.estimate(rgb,k)[0],expected)
            else:
                self.assertGreater(gains[0][0],gains[1][0])
                self.assertLess(gains[0][2],gains[1][2])
            for v in (0.,1.,10.):
                self.assertGreater(min(m9.estimate(np.full((15,21,3),v,'f'),k)[0]),0)

    def test_scene_color_and_order(self):
        rng=np.random.default_rng(62)
        data=rng.uniform(.04,.32,(384,512,3)).astype('f')
        photo=engine.Photo(Path('never.dng'),(),data,(slice(None),)*2,scene_referred=True)
        model=engine.Engine()
        for k in ('m9','m10r'):
            g=darkroom.Grade(target=k,grain=0,strength=0,chroma=0)
            x=model.analyze_preview(photo,g)[1]
            ctx=m9.camera(photo,k)
            self.assertEqual(len(ctx.samples),3600 if k=='m9' else 24576)
            model.analyze_preview(photo,replace(g,target='vivid'))
            model.analyze_preview(photo,replace(g,ev=150,contrast=5))
            np.testing.assert_array_equal(x,model.analyze_preview(photo,g)[1])
            self.assertIs(ctx,m9.camera(photo,k))

    def test_81_band_direct_integral(self):
        import m10r
        light=sp.OBS['D65']
        y,x,rgb=sp.loci(sp.N)
        idx=np.arange(15,len(y),67)
        spectra=sp.d65_grid()[idx].astype(float)*light
        for k,sf in [('m9',sp.m9_response()[0]),('m10r',m10r.response()[0])]:
            target=sf.copy()
            if k=='m9':
                target[:,1]*=sp.OBS['gr_ratio']
            expected=(spectra@target)/(light@sf[:,1])
            actual=sp.sample(rgb[idx,None].astype('f'),sp.table(light,sf,split_green=k=='m9'),stats=True)
            np.testing.assert_allclose(expected,actual[:,0],atol=1.e-6)

    def test_integer_reference(self):
        rng=np.random.default_rng(292)
        data=rng.random((8,64,3),dtype='f')*1.2
        data[0,:5]=[[0,0,0],[1,1,1],[2,0,0],[.25,.25,.25],[0,.9,.98]]
        for gain in ((16384,)*3,(22610,16384,32832),(32545,16384,22802)):
            known=[]
            for p in data.reshape(-1,3):
                codes=[int(np.rint(np.float32(min(x,1))*np.float32(16339)+np.float32(44))) for x in p]
                abc=[min(16383,44+((x-44)*g)//16384)-44 for x,g in zip(codes,gain)]
                mat=m9.MATRICES[2,int(abc[0]<abc[1])]
                known.append([m9.CURVES[2,max(0,min(2047,sum(x*int(y) for x,y in zip(abc,row))//65536))] for row in mat])
            np.testing.assert_array_equal(engine.display(m9.develop(data,gain)),np.array(known).reshape(data.shape))

    def test_scalar_only(self):
        rng=np.random.default_rng(11)
        color=rng.random((100,220,3),dtype='f')
        base=rng.uniform(.01,1,color.shape).astype('f')
        gray=np.full_like(base,.45)
        tinted=gray.copy()
        tinted[...,0]+=.24
        tinted[...,1]-=.24*.2126/.7152
        curve=np.zeros(3073,'f')
        a=m9.relight(color,base,gray,curve)
        b=m9.relight(color,base,tinted,curve)
        np.testing.assert_allclose(a,b,atol=5e-7)
        np.testing.assert_allclose(np.cross(a,color),0,atol=2e-7)
        self.assertLessEqual(a.max(),1.000001)
        np.testing.assert_allclose(m9.relight(color,base,gray,curve,missing=np.full(color.shape[:2],255)),color)
        np.testing.assert_allclose(m9.relight(color,base,gray,curve,transfer=np.zeros(color.shape[:2])),color)

    def test_zero_strength_no_model(self):
        model=engine.Engine()
        data=np.full((384,512,3),.18,'f')
        photo=engine.Photo(Path('x'),(),data,(slice(10,360),slice(0,512)))
        g=darkroom.Grade(target='m9',strength=0,grain=0,chroma=0)
        with patch.object(model,'_controls',side_effect=AssertionError('JTL should not run')):
            match=model.auto_exposure(photo,grade=g)
            self.assertLess(abs(match.target-match.after),1)
            scan=model.analyze_preview(photo,g)
        self.assertIsNone(scan[2])
        np.testing.assert_array_equal(scan[4]['m9_only'],scan[1])
        self.assertFalse(np.array_equal(scan[1],scan[3]))
        self.assertEqual(len(m9.camera(photo).samples),3600)
        self.assertEqual(model._analysis_cache,None)

    def test_relight_in_place_and_whole_frame(self):
        rng=np.random.default_rng(11)
        data=rng.uniform(0,1,(384,512,3)).astype('f')
        photo=engine.Photo(Path('x'),(),data,(slice(None),slice(None)))
        g=darkroom.Grade(target='m9',chroma=0,grain=0)
        model=engine.Engine()
        cand=engine.codes16(data**.8)
        cand[:,:,:1]//=2
        dest=np.empty_like(cand)
        frame=pipeline.Scene(data,.04)
        model._compose(photo,g,frame,cand,dest,None,lambda:False)
        ctx=m9.camera(photo)
        ref=m9.compose(ctx,g,data,frame.display_range()[0],engine.decode(cand.astype('f')/65535),
                       m9.global_tone(frame,cand,None),None,frame.display_range()[1])
        np.testing.assert_array_equal(dest,engine.codes16(ref))
        model._compose(photo,g,frame,cand,cand,None,lambda:False)
        np.testing.assert_array_equal(dest,cand)
