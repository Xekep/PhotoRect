import numpy as np
import pytest

import grading
from photo_core import adjust_photo, validate_project


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
def test_curves_preserve_source_precision_and_identity(dtype):
    original=np.arange(np.iinfo(dtype).max+1,dtype=dtype).reshape(-1,16)
    assert grading.apply(original,{}) is original
    np.testing.assert_array_equal(grading.apply(original,{'RGB':[[0,0],[90,90],[255,255]]}),original)
    actual=adjust_photo(original,light={'grade':{'ev':10}})
    assert actual.dtype==dtype and actual[0,0]==0
    assert int(actual.ravel()[10])>int(original.ravel()[10])
    assert np.all(actual[1:]>=actual[:-1])
    if dtype==np.uint16:assert len(np.unique(actual))>12000


def test_channel_and_picker():
    src=np.full((9,8,3),[75,90,105],np.uint8)
    out=grading.apply(src,grading.neutral(src))
    assert np.ptp(out)<=2
    green=grading.apply(src,{'G':[[0,0],[90,130],[255,255]]})
    assert green[0,0].tolist()==[75,130,105]
    with pytest.raises(ValueError):
        grading.neutral(np.zeros_like(src))


@pytest.mark.parametrize('bad',[{'ev':-31},{'white':50},{'black':126},{'R':[]},
                                {'RGB':[[0,0],[1,50],[1,90],[255,255]]},
                                {'G':[[0,0],[254,300]]},{'warmth':float('nan')}])
def test_invalid_curve_project(bad):
    with pytest.raises(ValueError):
        validate_project({'version':2,'light':{'grade':bad}})


def test_clip_only_preview():
    src=np.array([[[0,0,0],[255,255,255],[12,12,12]]],np.uint8)
    out=grading.clipping(src)
    assert src[0,0,2]==0 and out[0,0,2]==255 and out[0,1,1]<255
    np.testing.assert_array_equal(src[0,2],out[0,2])


def test_levels_and_exposure():
    gray=np.array([[0,50,100,150,255]],np.uint8)
    result=grading.apply(gray,{'black':50,'white':150})
    assert result.tolist()==[[0,0,128,255,255]]
    assert 136<=grading.apply(gray,{'ev':10})[0,2]<=139
