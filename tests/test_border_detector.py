"""Synthetic regressions: not a substitute for real archival camera pictures."""
import sys
from pathlib import Path
import numpy as np
import cv2
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photo_core import detect_photo_quad, photo_quad_candidates


def paper_photo(style):
    h,w=850,1250
    q=np.float32([[180,100],[1090,150],[1010,750],[145,710]])
    rng=np.random.default_rng(14)
    bg=np.full((h,w),170. if style=='low contrast' else 120.,np.float32)
    if style=='textured table':
        bg+=rng.normal(0,7,(h,w)).astype(np.float32)
        for x in range(0,w,22):cv2.line(bg,(x,0),(x,h),170,2)
    if style=='uneven light':
        y,x=np.mgrid[:h,:w]
        bg+=x/w*35+y/h*22-26
    paper=np.full((660,960),173 if style!='low contrast' else 175,np.float32)
    paper+=rng.normal(0,8,paper.shape).astype(np.float32)
    cv2.ellipse(paper,(460,300),(200,240),0,0,360,110,-1)
    cv2.ellipse(paper,(490,270),(115,145),0,0,360,165,-1)
    for i in range(17):
        pt1=tuple(map(int,rng.integers([0,0],[960,660])))
        pt2=tuple(map(int,rng.integers([0,0],[960,660])))
        cv2.line(paper,pt1,pt2,int(rng.integers(80,240)),int(rng.integers(1,5)))
    if style=='inner border':
        cv2.rectangle(paper,(70,60),(890,590),0,12)
    if style=='low contrast':
        paper=paper*.4+165*.6
    transform=cv2.getPerspectiveTransform(np.float32([[0,0],[959,0],[959,659],[0,659]]),q)
    warp=cv2.warpPerspective(paper,transform,(w,h))
    mask=cv2.warpPerspective(np.full(paper.shape,255,np.uint8),transform,(w,h))
    img=np.where(mask>128,warp,bg)
    if style=='broken border':
        cv2.line(img,(190,102),(480,119),120,7)
        cv2.line(img,(148,715),(148,495),120,7)
    return np.clip(img,0,255).astype(np.uint8),q


@pytest.mark.parametrize('style', ['normal','inner border','textured table','uneven light','broken border','low contrast'])
def test_detect_print_not_internal_artwork(style):
    img,reference=paper_photo(style)
    q,ok,note=detect_photo_quad(img)
    err=np.max(np.linalg.norm(reference-q,axis=1))
    assert err<18, f'{style}, err={err:.1f}, {note}'
    if style!='low contrast':assert ok,note


def test_candidates_and_background_safety():
    img,actual=paper_photo('inner border')
    candidates=photo_quad_candidates(img,maximum=5)
    assert len(candidates)>=2
    assert np.max(np.linalg.norm(candidates[0].corners-actual,axis=1))<18
    blank=np.full_like(img,110)
    q,ok,_=detect_photo_quad(blank)
    assert not ok
    assert q.shape==(4,2)
