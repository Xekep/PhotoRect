"""Regression coverage for curved paper boundaries and curved rectification."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_boundary import paper_background_quad
from photo_core import is_valid_curves, rectify, straight_curves


class CurvedBoundaryTests(unittest.TestCase):
    def test_bent_print_on_grid_paper(self):
        h,w = 960,720
        t = np.linspace(0,1,h)
        left = 27+20*np.sin(np.pi*t)
        right = 675+15*t-20*np.sin(np.pi*t)
        image = np.full((h,w,3),(215,230,226),np.uint8)
        for x in range(0,w,24):
            cv2.line(image,(x,0),(x,h-1),(181,198,195),1)
        for y in range(0,h,24):
            cv2.line(image,(0,y),(w-1,y),(181,198,195),1)
        for y in range(h):
            image[y,round(left[y]):round(right[y])+1] = (50,124,235)
        cv2.ellipse(image,(350,320),(150,200),0,0,360,(221,177,145),-1)
        proposal = paper_background_quad(image)
        self.assertIsNotNone(proposal)
        self.assertIsNotNone(proposal.curves)
        self.assertTrue(is_valid_curves(proposal.corners,proposal.curves))
        rows = np.rint(proposal.curves[1,:,1]).astype(int)
        self.assertLess(np.abs(proposal.curves[1,:,0]-right[rows]).max(),4)
        self.assertLess(np.abs(proposal.curves[3,::-1,0]-left[rows]).max(),4)
        crop = rectify(image,proposal.corners,curves=proposal.curves)
        self.assertLess(np.mean(crop[:,0,0]>120),.025)
        self.assertLess(np.mean(crop[:,-1,0]>120),.025)

    def test_four_curves_map_to_output_edges(self):
        y,x = np.mgrid[:240,:320]
        image = np.stack([x,y,np.full_like(x,100)],axis=2).astype(np.uint16)
        q = np.float32([[30,25],[280,30],[275,210],[35,205]])
        curves = straight_curves(q)
        wave = 10*np.sin(np.linspace(0,np.pi,curves.shape[1]))
        curves[0,:,1] += wave
        curves[1,:,0] -= wave
        curves[2,:,1] -= wave
        curves[3,:,0] += wave
        self.assertTrue(is_valid_curves(q,curves))
        crop = rectify(image,q,curves=curves)
        self.assertEqual(crop.dtype,np.uint16)
        paths = [crop[0],crop[:,-1],crop[-1,::-1],crop[::-1,0]]
        for path,edge in zip(paths,curves):
            t = np.linspace(0,1,len(edge))
            u = np.linspace(0,1,len(path))
            expected = np.column_stack([np.interp(u,t,edge[:,k]) for k in range(2)])
            self.assertLess(np.abs(path[:,:2]-expected).max(),2)

    def test_reject_folded_curves(self):
        q = np.float32([[10,10],[110,10],[110,110],[10,110]])
        curves = straight_curves(q)
        curves[0,32] = curves[0,4]
        self.assertFalse(is_valid_curves(q,curves))


if __name__ == '__main__':
    unittest.main()
