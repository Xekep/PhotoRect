"""Stage dependencies must be identical for preview and native export."""
from unittest.mock import Mock

import numpy as np
import pytest

import ai_pack
import grading
import light_tools
import photo_core as pc
import photo_jobs as jobs
from monochrome import COLOR_MODES, MonoSettings
from restoration import mix_noise


def ignore(_):
    pass


def plan(image, previous=None, **kwargs):
    h,w=image.shape[:2]
    args=dict(source=image,quad=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),
              curves=None,ratio=None,tone=(False,1,0,0,0),glare=None,
              strokes=[],mask=None,method='telea',radius=2.2,noise=35)
    result=jobs.RenderPlan(**{**args,**kwargs})
    result.reuse(previous)
    return result


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('shape',[(80,120),(80,120,3)])
def test_all_profiles_and_strengths_share_prediction(monkeypatch,dtype,shape):
    image=np.random.default_rng(17).integers(0, np.iinfo(dtype).max,shape,dtype)
    prediction=np.flip(image,axis=0).copy()
    infer=Mock(return_value=prediction)
    monkeypatch.setattr(ai_pack,'infer',infer)
    current=plan(image,tone=('portrait',1,0,0,0))
    current.adjusted(ignore)
    infer.assert_not_called()
    current.repaired(ignore)
    for mode in COLOR_MODES:
        mono=MonoSettings(mode,80,(12,0,-10,0,0,17,0,0)) if mode!='color' else False
        tone=(mono,1.04,-3,0,0,{'grade':{'ev':4,'warmth':18,'black':6},'shadows':18})
        prev=current
        current=plan(image,prev,tone=tone)
        assert current.restored is prev.restored
        expected=pc.adjust_photo(mix_noise(image,prediction,35),*tone)
        np.testing.assert_array_equal(current.repaired(ignore),expected)
    for strength in (75,100,0,20,35):
        current=plan(image,current,noise=strength)
        np.testing.assert_array_equal(current.repaired(ignore),mix_noise(image,prediction,strength))
    infer.assert_called_once_with('noise',image,ignore)
    np.testing.assert_array_equal(prediction,image[::-1])


def test_repair_before_grade_and_invalidation(monkeypatch):
    image=np.full((80,120,3),100,np.uint8)
    monkeypatch.setattr(ai_pack,'infer',lambda *_: image+20)
    mask=np.zeros(image.shape[:2],np.uint8)
    mask[20:30,30:46]=255
    repairs=Mock(wraps=pc.apply_repairs)
    monkeypatch.setattr(jobs,'apply_repairs',repairs)
    old=plan(image,mask=mask,tone=('film',1,15,0,0))
    old.repaired(ignore)
    np.testing.assert_array_equal(repairs.call_args.args[0],image+7)
    new=plan(image,old,mask=mask.copy(),tone=('neutral',1,0,0,0))
    assert new.repaired(ignore).ndim==2
    repairs.assert_called_once()
    for change in (dict(mask=None),dict(mask=255-mask),dict(method='ns'),
                   dict(radius=3),dict(strokes=[dict(kind='erase')]),dict(noise=80)):
        fresh=plan(image,old,**{'mask':mask,**change})
        assert fresh.filtered is old.filtered and fresh.restored is None
    for change in (dict(ratio=1.),dict(quad=old.quad+1),dict(curves=pc.straight_curves(old.quad)),
                   dict(glare=(image,mask)),dict(source=image.copy())):
        fresh=plan(image,old,mask=mask,**change)
        assert fresh.filtered is fresh.restored is None


def test_light_between_exposure_and_curves():
    image=np.random.default_rng(12).integers(0,256,(80,120,3),np.uint8)
    wb={'warmth':30,'tint':-20,'ev':6}
    levels={'black':15,'white':232}
    light={'highlights':-35,'shadows':25}
    expected=grading.apply(image,wb)
    expected=light_tools.enhance(expected,light)
    expected=grading.apply(expected,levels)
    expected=pc.adjust_photo(expected,'film')
    actual=pc.adjust_photo(image,'film',light={**light,'grade':{**wb,**levels}})
    np.testing.assert_array_equal(actual,expected)
