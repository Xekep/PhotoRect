"""Regression tests for multiple individual prints on a white scan."""
from pathlib import Path
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from border_detector import photo_quad_candidates


class ScanBoundaryTests(unittest.TestCase):
    def _check_layout(self, boxes):
        rng = np.random.default_rng(9)
        image = np.full((1000, 800), 252, np.uint8)
        expected = []
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            patch = np.clip(rng.normal([80, 175, 110][i], 8,
                                       (y1-y0, x1-x0)), 0, 255).astype(np.uint8)
            cv2.circle(patch, (patch.shape[1]//2, patch.shape[0]//2), 90, 100, 3)
            image[y0:y1, x0:x1] = patch
            expected.append(np.float32([[x0,y0], [x1-1,y0],
                                        [x1-1,y1-1], [x0,y1-1]]))
        proposals = photo_quad_candidates(image)
        self.assertEqual(len(proposals), len(expected))
        for proposal, quad in zip(proposals, expected):
            error = np.linalg.norm(proposal.corners-quad, axis=1).max()
            self.assertLess(error, 5)

    def test_six_warm_prints_on_offwhite_bed(self):
        sheet = np.full((1440,1060,3), (234,237,241), np.uint8)
        expected = []
        for row in range(3):
            for col in range(2):
                q = cv2.boxPoints(((265+col*530,240+row*480),(460,420),
                                   -2.0 if col else 1.5))
                cv2.fillConvexPoly(sheet,np.int32(q),(227,215,189))
                cv2.circle(sheet,tuple(np.int32(q.mean(0))),85,(86,72,66),-1)
                expected.append(q.mean(0))
        results = photo_quad_candidates(sheet, maximum=12)
        self.assertEqual(len(results),6)
        for proposal in results:
            self.assertEqual(proposal.origin,'Фото на скане')
            self.assertLess(min(np.linalg.norm(proposal.corners.mean(0)-p) for p in expected),6)

    def test_two_photos_with_paper_gutter(self):
        self._check_layout([(20,50,370,540), (420,55,770,545)])

    def test_three_photos_with_touching_edges(self):
        self._check_layout([(140,10,650,335), (140,335,650,660), (140,665,650,990)])


    def test_white_portrait_with_invisible_bottom_margin(self):
        image = np.full((1000,800),255,np.uint8)
        cv2.line(image,(110,120),(330,120),165,2)
        cv2.line(image,(110,120),(110,450),247,1)
        cv2.line(image,(330,120),(330,450),247,1)
        cv2.ellipse(image,(220,220),(65,75),0,0,360,50,-1)
        cv2.fillConvexPoly(image,np.int32([[188,242],[252,242],[310,415],[122,415]]),80)
        image[190:510,470:690] = 100
        proposals = photo_quad_candidates(image)
        self.assertEqual(len(proposals),2)
        expected = np.float32([[110,120],[330,120],[330,450],[110,450]])
        self.assertLess(np.linalg.norm(proposals[0].corners-expected,axis=1).max(),5)


if __name__ == '__main__':
    unittest.main()
