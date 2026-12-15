import numpy as np
import cv2
import pytest

import ai_pack
from photo_core import (draw_strokes,draw_strokes_crop,apply_repairs,apply_clones,
                        save_project,load_project)
from photo_jobs import RenderPlan
import restoration


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('channels',[1,3])
def test_heal_preserves_texture_and_matches_local_level(dtype,channels):
    factor = 257 if dtype==np.uint16 else 1
    src = np.full((101,101),150,dtype)
    src[:,:50] = 70
    src[50,20] = 77
    src[50,80] = 255
    src *= factor
    if channels==3:
        src = cv2.cvtColor(src,cv2.COLOR_GRAY2RGB)
    edit = dict(kind='heal',source=[.2,.5],points=[[.8,.5]],radius=.1,feather=.4)
    out = apply_clones(src,[edit])
    assert np.all(out[50,80]==157*factor)
    assert np.all(out[50,79]==150*factor)
    assert np.array_equal(src[:,:60],out[:,:60])
    assert np.all(src[50,80]==255*factor)


def test_feather_is_inside_stamp():
    src=np.zeros((101,101),np.uint8)
    src[:,:50]=200
    edit=dict(kind='clone',source=[.2,.5],points=[[.8,.5]],radius=.1,feather=.7)
    out=apply_clones(src,[edit])
    assert out[50,80]==200 and 0<out[50,90]<200 and out[50,91]==0


def test_lasso_and_eraser_on_zoom_and_project(tmp_path):
    edits=[dict(kind='lasso',points=[[.2,.2],[.8,.2],[.8,.8],[.2,.8]]),
           dict(kind='erase',points=[[.5,.5]],radius=.03),
           dict(kind='heal',points=[[.3,.1]],radius=.01,source=[.2,.1])]
    path=tmp_path/'test.json'
    save_project(path,dict(version=2,strokes=edits))
    assert load_project(path)['strokes']==edits
    mask,clones=draw_strokes((101,101),edits)
    assert clones==edits[2:] and mask[50,50]==0 and mask[40,40]==255
    assert np.array_equal(mask[25:80,10:70],draw_strokes_crop(mask.shape,(10,25,60,55),edits))


def test_lama_crops_context_and_never_changes_unselected(monkeypatch):
    def infer(mode,image,report,mask):
        assert mode=='lama' and max(image.shape[:2])<300
        assert mask.shape==image.shape[:2]
        return np.full_like(image,34400)
    monkeypatch.setattr(ai_pack,'infer',infer)
    image=np.full((1200,1700,3),11230,np.uint16)
    selection=np.zeros(image.shape[:2],np.uint8)
    selection[35:49,630:650]=255
    out,_=apply_repairs(image,[],selection,'lama')
    assert np.all(out[selection!=0]==34400)
    assert np.array_equal(image[selection==0],out[selection==0])
    with pytest.raises(ValueError):
        restoration.remove(image,np.full_like(selection,255),print)


def test_dust_at_tile_seam_and_real_edges():
    gray=np.full((1026,1080),125,np.uint8)
    gray[:,100:300]=10
    gray[1023,1024]=245
    gray[60,38]=0
    mask,_=restoration.propose(gray,45,False,True,False,False,print)
    assert np.count_nonzero(mask)==2
    assert mask[1023,1024] and mask[60,38]


def test_automatic_mask_respects_face_exclusions(monkeypatch):
    def protect(image,mask,report):
        mask[:,50:80]=0
        return 1
    monkeypatch.setattr(restoration,'protect_faces',protect)
    monkeypatch.setattr(ai_pack,'infer',lambda mode,image,report:image)
    gray=np.zeros((160,180),np.uint8)
    gray[20:23,:]=255
    mask,count=restoration.propose(gray,50,True,False,True,True,print)
    assert mask[21,10] and not mask[21,54] and count==1


def test_plan_caches_denoising_and_preserves_archive(monkeypatch):
    calls=[]
    def predict(mode,src,report):
        calls.append(mode)
        return np.full_like(src,110)
    monkeypatch.setattr(ai_pack,'infer',predict)
    src=np.full((64,72),90,np.uint16)
    plan=RenderPlan(src,None,None,None,(False,1.,0,0.),None,[],None,'telea',2.,rect=src,noise=25)
    for _ in range(2):
        assert np.all(plan.repaired(print)==95)
    assert calls==['noise']
    assert np.all(plan.geometry(print)==90)


def test_broken_weights_are_rejected(tmp_path):
    bad=tmp_path/'test.pt'
    bad.write_bytes(b'unexpected')
    with pytest.raises(ValueError):
        ai_pack.verify(bad,ai_pack.MODELS['big-lama.pt'][1])
