"""Contracts for direct Linear DNG, before spectral sampling or tone mapping."""
import unittest
import numpy as np
import adobe_highlights as high
import capture

class AdobeFront(unittest.TestCase):
    fixed=np.array([[3.109,-.569,.026],[-.35,1.694,-.709],[-.028,-.472,2.028]],'f')

    def test_lower_bounds_and_observed_details(self):
        y,x=np.indices((72,135))
        raw=np.stack([x/81,y/34,.43+.01*((x+y)%12)],2).clip(0,1).astype('f')
        raw[30:68,89:96,:]=1.
        before=raw.copy()
        restored=high.recover(raw,self.fixed)
        np.testing.assert_array_equal(raw,before)
        mask=capture.loss(raw)==0
        np.testing.assert_array_equal(restored[mask],raw[mask])
        self.assertTrue(np.all(np.isfinite(restored)))
        self.assertTrue(np.all(restored>=raw))
        self.assertGreater(restored.max(),1.)
        self.assertRaises(InterruptedError,high.recover,raw,self.fixed,lambda:True)

    def test_wholly_lost_cells_no_camera_magenta(self):
        raw=np.ones((86,111,3),'f')
        rendered=high.recover(raw,self.fixed) @ self.fixed.T
        self.assertLess(float(np.ptp(rendered,axis=2).max()),1e-5)

    def test_no_transform_on_clean_data(self):
        a=np.full((64,80,3),.40,'f')
        self.assertIs(high.recover(a,self.fixed),a)
