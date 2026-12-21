import numpy as np
import pytest

from color_tools import DEFAULT, blend, suggest
from dark_scan import recover
from photo_core import ToneCache, adjust_photo, validate_project


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('rgb',[True,False])
def test_dark_print_recovery(dtype,rgb):
    rng=np.random.default_rng(521)
    density=np.full((780,520),58.)
    density[:,260:]=104
    noisy=density+rng.normal(0,4,density.shape)
    if rgb:noisy=np.stack([noisy+2,noisy,noisy-4],axis=2)
    src=np.rint(noisy*(np.iinfo(dtype).max/255)).astype(dtype)
    saved=src.copy()
    goal=suggest(src,'rescue')
    auto=dict(mode='rescue',original='color',base=DEFAULT,goal=goal,strength=100)
    light={'grade':{'auto':auto,'ripple':goal['ripple']}}
    validate_project({'version':2,'light':light})
    plain=recover(src,100,0)
    cache=ToneCache()
    full=adjust_photo(src,light=light,cache=cache)
    assert full.dtype==dtype and full.shape==src.shape
    assert full.mean()>src.mean()
    assert full[:,:200].std()<plain[:,:200].std()*.85
    assert full[:,260].mean()-full[:,259].mean()>(src[:,260].mean()-src[:,259].mean())*1.6
    area=np.s_[230:540,90:400]
    assert adjust_photo(src,region=area,light=light) is None
    np.testing.assert_array_equal(adjust_photo(src,region=area,light=light,cache=cache),full[area])
    np.testing.assert_array_equal(src,saved)
    auto['strength']=0
    light['grade']['ripple']=0
    np.testing.assert_array_equal(adjust_photo(src,light=light,cache=cache),src)


def test_old_auto_projects_and_presets():
    old={k:v for k,v in DEFAULT.items() if k!='ripple'}
    auto=dict(mode='dark',original='color',base=old,goal={**old,'ev':10},strength=100)
    validate_project({'version':2,'light':{'grade':{'auto':auto}}})
    assert blend(auto,50,{**DEFAULT,'ev':10})=={**DEFAULT,'ev':5}
    for invalid in (110,-2,False,3.5):
        with pytest.raises(ValueError):
            validate_project({'version':2,'light':{'grade':{'ripple':invalid}}})


def test_recovery_does_not_stretch_blank_or_bright_paper():
    for value in (0,42,243):
        src=np.full((300,500),value,np.uint8)
        np.testing.assert_array_equal(recover(src,100,82),src)
    bright=np.tile(np.arange(126,255,dtype=np.uint8),(260,1))
    np.testing.assert_array_equal(recover(bright,100,0),bright)


def test_no_seams_at_strip_boundaries():
    src=np.random.default_rng(321).integers(40,120,(830,1460),np.uint8)
    # Mirroring moves the strip boundaries without moving the content.
    a=recover(src,100,90)
    b=recover(src[::-1].copy(),100,90)[::-1]
    np.testing.assert_allclose(a,b,atol=1)
