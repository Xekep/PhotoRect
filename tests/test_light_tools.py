import json

import cv2
import numpy as np
import pytest

from light_tools import enhance
from photo_core import adjust_photo, load_project
import restoration


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('channels', [1,3])
def test_tonal_controls_without_requantization(dtype, channels):
    factor = np.iinfo(dtype).max/255
    image = np.full((243,301),round(120*factor),dtype)
    image[:80] = round(40*factor)
    image[-80:] = round(208*factor)
    if channels == 3:
        image = np.repeat(image[...,None],3,axis=2)
    previous = image.copy()
    assert np.array_equal(image,adjust_photo(image,light={}))
    out = adjust_photo(image,light=dict(shadows=70, highlights=-70))
    assert np.all(out[0]>image[0]) and np.all(out[-1]<image[-1])
    assert out.shape==image.shape and out.dtype==image.dtype
    assert np.array_equal(previous,image)
    if dtype==np.uint16:assert np.any(out%257!=0)


def test_detail_contrast_and_retinex():
    image=np.full((320,340),148,np.uint8)
    image[:,::12]=156
    image=cv2.GaussianBlur(image,(3,3),.7)
    image[:,170:]+=55
    enhanced=enhance(image,dict(clahe=65))
    assert enhanced[:,20:140].std()>image[:,20:140].std()
    balanced=enhance(image,dict(retinex=75))
    assert np.ptp([balanced[:,:80].mean(),balanced[:,-80:].mean()])<55
    assert balanced[:,20:140].std()>image[:,20:140].std()


def test_chroma_outlier_reduced_without_removing_sepia():
    original=np.full((150,160,3),[186,172,154],np.uint8)
    original[75,80]=[132,120,225]
    restored=enhance(original,dict(spots=100))
    assert np.array_equal(restored[:60],original[:60])
    assert restored[75,80,0]>restored[75,80,2]
    assert abs(int(cv2.cvtColor(original,cv2.COLOR_RGB2GRAY)[75,80])-
               int(cv2.cvtColor(restored,cv2.COLOR_RGB2GRAY)[75,80]))<=1


def test_local_brush_is_feathered_and_independently_erasable():
    image=np.full((1500,1800),120,np.uint8)
    stroke=dict(points=[[.3,.5],[.7,.5]],radius=.1,light=50,detail=0)
    changed=enhance(image,dict(brush=[stroke]))
    assert changed[750,900]>changed[864,900]>120
    assert np.array_equal(changed[:580],image[:580])
    eraser=dict(stroke,points=[[.5,.5]],erase=True)
    cleared=enhance(image,dict(brush=[stroke,eraser]))
    assert cleared[750,900]==120 and cleared[750,580]==changed[750,580]


def test_face_selection_uses_position_and_rejects_ambiguous_or_missing():
    left=[20,30,20,40]
    right=[140,30,20,40]
    settings=[[.15,.5,28],[.75,.5,0]]
    assert restoration.face_levels([right,left],(100,200),settings)==[0,28]
    assert restoration.face_levels([right],(100,200),settings)==[0]
    assert restoration.face_levels([left,left],(100,200),settings)==[0,0]


@pytest.mark.parametrize('bad',[
    dict(light={'clahe':101}),dict(light={'brush':[dict(radius=20)]}),
    dict(face_levels=[[.9, .5, 120]]),dict(face_levels=[[.9,float('nan'),10]])])
def test_project_invalid_light_rejected(tmp_path,bad):
    path=tmp_path/'invalid.json'
    path.write_text(json.dumps(dict(version=2,**bad)))
    with pytest.raises(ValueError):
        load_project(path)
