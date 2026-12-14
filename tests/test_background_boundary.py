"""Regression cases for a photo partly outside the camera frame.

The real family photographs that inspired these cases are intentionally NOT
bundled with this application.
"""
from pathlib import Path
import sys
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paper_boundary import paper_background_quad


def test_cropped_photo_top_edge_not_horizon_or_coat():
    rng=np.random.default_rng(24)
    h,w=800,600
    arr=np.full((h,w),225,np.float32)
    y0=224
    arr[y0:]=155
    arr+=rng.normal(0,2,(h,w)).astype(np.float32)
    cv2.line(arr,(0,480),(w-1,470),100,4)  # internal sea horizon
    cv2.rectangle(arr,(180,510),(370,780),75,-1)  # dark clothing
    out=np.clip(arr,0,255).astype(np.uint8)
    result=paper_background_quad(out)
    assert result is not None
    q=result.corners
    assert max(abs(q[0,1]-y0),abs(q[1,1]-y0))<25
    assert q[0,0]<=3 and q[1,0]>=w-4
    assert q[2,1]>=h-4


def test_cropped_photo_side_edges_not_inner_border():
    rng=np.random.default_rng(25)
    h,w=500,1100
    arr=np.full((h,w),230,np.float32)
    left,right=140,960
    arr[:,left:right]=188
    arr[:,left:right]+=rng.normal(0,3,(h,right-left)).astype(np.float32)
    cv2.line(arr,(190,0),(190,h-1),18,7)  # strong dark inner frame
    cv2.line(arr,(900,0),(900,h-1),18,7)  # strong dark inner frame
    cv2.rectangle(arr,(360,110),(700,440),65,-1)
    result=paper_background_quad(np.clip(arr,0,255).astype(np.uint8))
    assert result is not None
    q=result.corners
    assert abs(q[0,0]-left)<22
    assert abs(q[1,0]-right)<22
    assert abs(q[0,1])<2 and abs(q[2,1]-(h-1))<2
