from pathlib import Path
import sys
import numpy as np
import cv2
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photo_core import (
    detect_photo_quad, rectify, load_rgb, save_lossless, fit_image, output_size,
    adjust_photo, suggest_scratch_mask, inpaint_image, draw_strokes, apply_repairs,
    apply_clones, correct_illumination, find_glare_replacements, composite_glare,
    save_project, load_project, order_quad,
)


def synthetic_quad():
    canvas=np.full((900,1200,3),105,np.uint8)
    quad=np.float32([[130,100],[1030,80],[1090,800],[100,790]])
    cv2.fillConvexPoly(canvas,quad.astype('int32'),(230,230,230))
    cv2.polylines(canvas,[quad.astype('int32')],True,(10,10,10),8)
    cv2.circle(canvas,(500,400),150,(75,75,75),-1)
    return canvas,quad


def test_quad_multimethod():
    img,q=synthetic_quad()
    found,ok,note=detect_photo_quad(img)
    assert ok,note
    assert np.max(np.linalg.norm(found-q,axis=1))<16
    assert rectify(img,found).ndim==3


def test_fallback_nofake_quad():
    q,ok,_=detect_photo_quad(np.full((500,700,3),115,np.uint8))
    assert not ok
    assert q.shape==(4,2)


def test_ratio_protects_faces():
    q=np.float32([[10,10],[260,14],[271,360],[5,365]])
    w,h=output_size(q,2/3)
    assert abs(w/h-2/3)<.005
    assert np.array_equal(order_quad(q[[2,0,1,3]]),q)


def test_no_auto_exposure():
    src=np.array([[[0,5,10],[70,80,90],[255,255,255]]],np.uint8)
    assert np.array_equal(adjust_photo(src,False,1,0,0),src)
    assert np.array_equal(adjust_photo(src,False,1,-20,0)[0,1],[50,60,70])


def test_illumination_off_and_preserves_median():
    y,x=np.mgrid[:400,:600]
    field=(100+(x/600)*65).astype('uint8')
    assert np.array_equal(correct_illumination(field,0),field)
    corrected=correct_illumination(field,.8)
    assert corrected[200,50]>field[200,50]
    assert corrected[200,550]<field[200,550]
    assert abs(float(np.mean(corrected))-float(np.mean(field)))<8


def test_scratch_mask_proposal_only():
    src=np.full((500,700),120,np.uint8)
    cv2.line(src,(10,220),(690,220),245,2)
    suggested=suggest_scratch_mask(src,50)
    assert suggested[220,300]>0
    assert suggested[50,50]==0
    result=inpaint_image(src,suggested)
    assert result[220,300]<src[220,300]


def test_vector_strokes_full_resolution_and_eraser():
    edits=[{'kind':'paint','points':[[.1,.5],[.9,.5]],'radius':.01},
           {'kind':'erase','points':[[.5,.5]],'radius':.02}]
    low,_=draw_strokes((200,300),edits)
    hi,_=draw_strokes((1600,2400),edits)
    assert low[100,75]==255
    assert hi[800,600]==255
    assert low[100,150]==0
    assert hi[800,1200]==0
    assert hi.sum()>low.sum()


def test_clone_uses_real_pixels_only():
    src=np.full((100,100),120,dtype=np.uint8)
    cv2.circle(src,(20,20),7,40,-1)
    clone=[{'kind':'clone','points':[[.80,.80]],'source':[.20,.20],'radius':.09}]
    out=apply_clones(src,clone)
    assert out[80,80]==40
    assert out[40,40]==120


def test_inpaint_gray_uint16_and_rgb_uint16():
    src=np.full((100,100),20000,np.uint16)
    src[50,50]=62000
    mask=np.zeros(src.shape,np.uint8);mask[48:53,48:53]=255
    repaired=inpaint_image(src,mask,2.2,'ns')
    assert repaired.dtype==np.uint16
    assert repaired[50,50]<62000
    src3=np.stack((src,src,src),axis=2)
    out3=inpaint_image(src3,mask,2.2,'telea')
    assert out3.dtype==np.uint16
    assert out3.shape==src3.shape


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('mode',['gray','rgb'])
@pytest.mark.parametrize('extension',['.png','.tif'])
def test_lossless_io_8_and_16(tmp_path,dtype,mode,extension):
    maxval=np.iinfo(dtype).max
    rng=np.random.default_rng(33)
    shape=(110,130) if mode=='gray' else (110,130,3)
    src=rng.integers(0,maxval+1,shape,dtype=dtype)
    path=tmp_path/('снимок'+extension)
    save_lossless(path,src)
    read=load_rgb(path)
    assert read.dtype==dtype
    assert np.array_equal(src,read)


def test_project_round_trip_and_validation(tmp_path):
    path=tmp_path/'family.photorect.json'
    obj={'version':2,'source':'photo.tiff','strokes':[{'kind':'paint','points':[[.15,.4]],'radius':.005}]}
    save_project(path,obj)
    assert load_project(path)==obj
    path.write_text('{"version":1}',encoding='utf-8')
    with pytest.raises(ValueError):load_project(path)


def test_glare_blending_only_at_mask():
    first=np.full((100,100),120,np.uint8)
    second=np.full((100,100),30,np.uint8)
    mask=np.zeros((100,100),np.uint8);mask[20:45,20:45]=255
    result=composite_glare(first,second,mask)
    assert result[50,50]==120
    assert result[30,30]<120


def test_nonmatching_masks_prohibited():
    with pytest.raises(ValueError):
        inpaint_image(np.zeros((10,10),np.uint8),np.zeros((11,11),np.uint8))


def test_crop_mask_matches_full_canvas():
    from photo_core import draw_strokes_crop
    stroke=[{'kind':'paint','points':[[.05,.05],[.95,.95]],'radius':.005},
            {'kind':'erase','points':[[.5,.5]],'radius':.009}]
    full,_=draw_strokes((600,1000),stroke)
    region=(220,130,300,250)
    crop=draw_strokes_crop((600,1000),region,stroke)
    x,y,w,h=region
    assert np.count_nonzero(crop!=full[y:y+h,x:x+w]) < 0.002*(w*h)


def test_glare_alignment_avoids_white_reflection():
    src=np.random.default_rng(42).integers(40,175,(260,390),dtype=np.uint8)
    src=cv2.GaussianBlur(src,(5,5),0)
    cv2.putText(src,'ARCHIVE',(80,100),cv2.FONT_HERSHEY_SIMPLEX,1.1,230,3)
    glare=src.copy()
    cv2.circle(glare,(130,185),24,255,-1)
    aligned,mask,quality=find_glare_replacements(glare,src)
    assert quality>.85
    assert mask[185,130]>0
    assert mask[20,20]==0
    result=composite_glare(glare,aligned,mask)
    assert result[185,130]<glare[185,130]
