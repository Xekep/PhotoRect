from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest

import color_tools as ct
import light_tools
import photo_core as pc


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('rgb',[True,False])
def test_auto_modes_restore_ranges_and_use_native_depth(dtype,rgb):
    limit=np.iinfo(dtype).max
    gray=np.tile(np.linspace(.39,.73,160),(100,1))
    image=((gray[...,None]*[1,.9,.7] if rgb else gray)*limit).astype(dtype)
    original=image.copy()
    for mode in ct.MODES:
        v=ct.suggest(image,mode)
        assert v.keys()==ct.RANGES.keys()
        assert all(type(v[k]) is int and lo<=v[k]<=hi for k,(lo,hi,_) in ct.RANGES.items())
        a=dict(mode=mode,strength=100,goal=v,base=ct.DEFAULT,original='color')
        ct.validate({'auto':a})
        assert ct.blend(a,0,v)==ct.DEFAULT
        assert ct.blend(a,60,{**v,'ev':v['ev']+3})['ev']==round(v['ev']*.6)+3
        if mode=='faded':
            light={k:v[k] for k in ('highlights','shadows')}
            light['grade']={k:v[k] for k in v if k not in light and k!='contrast'}
            out=pc.adjust_photo(image,contrast=v['contrast']/100,light=light)
            assert out.dtype==dtype and np.ptp(out)>np.ptp(image)
        if mode=='cast' and rgb:assert v['warmth']<0
        if mode=='archive' or not rgb:
            assert v['warmth']==v['tint']==v['saturation']==v['vibrance']==0
    np.testing.assert_array_equal(image,original)


def test_auto_excludes_paper_and_handles_empty_range():
    image=np.full((300,300,3),45,np.uint8)
    image[:,150:]=108
    v=ct.suggest(image,'dark')
    image[:10]=image[-10:]=255
    assert ct.suggest(image,'dark')==v and v['ev']>0 and v['shadows']>0
    assert ct.suggest(np.zeros_like(image),'natural')==ct.DEFAULT


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
def test_hsl_wraps_red_and_preserves_other_ranges(dtype):
    limit=np.iinfo(dtype).max
    image=(np.array([[[200,40,42],[200,42,40],[35,180,35],[40,40,175],[100,100,100]]])*(limit//255)).astype(dtype)
    rows=[[0,0,0] for _ in range(8)]
    rows[0]=[50,-30,20]
    result=pc.adjust_photo(image,light={'grade':{'hsl':rows}})
    assert result.dtype==dtype
    assert np.all(result[0,:2,1]>image[0,:2,1])
    np.testing.assert_allclose(result[0,2:],image[0,2:],atol=1)
    gray=ct.mix(image,{'saturation':-100})
    assert not np.ptp(gray,axis=2).any()
    assert np.ptp(ct.mix(image,{'vibrance':80})[0,0])>np.ptp(image[0,0])


@pytest.mark.parametrize('data',[{'hsl':[]},{'hsl':[[0,0,0]]*7+[[0,0,101]]},
        {'saturation':1.2},{'vibrance':-101},{'auto':{}},{'auto':{'mode':[]}}])
def test_invalid_grading_data(data):
    with pytest.raises(ValueError):
        pc.validate_project(dict(version=2,light={'grade':data}))


def test_viewport_matches_export_and_reuses_light_for_curves_hsl_and_mono(monkeypatch):
    src=np.random.default_rng(1).integers(0,65536,(385,544,3),np.uint16)
    cache=pc.ToneCache()
    region=np.s_[32:185,122:493]
    light={'shadows':24,'grade':{'ev':3}}
    enhance=Mock(wraps=light_tools.enhance)
    monkeypatch.setattr(light_tools,'enhance',enhance)
    assert pc.adjust_photo(src,light=light,cache=cache,region=region) is None
    pc.adjust_photo(src,light=light,cache=cache)
    for key,value in [('R',[[0,0],[123,147],[255,255]]),('saturation',40),
                      ('hsl',[[9,-10,5]]*8)]:
        light=deepcopy(light)
        light['grade'][key]=value
        tile=pc.adjust_photo(src,'film',1.05,-4,light=light,cache=cache,region=region)
        full=pc.adjust_photo(src,'film',1.05,-4,light=light,cache=cache)
        np.testing.assert_array_equal(tile,full[region])
    enhance.assert_called_once()
    np.testing.assert_array_equal(full,pc.adjust_photo(src,'film',1.05,-4,light=light))
    assert pc.adjust_photo(src,light={**light,'shadows':1},cache=cache,region=region) is None
    assert pc.adjust_photo(src.copy(),light=light,cache=cache,region=region) is None
