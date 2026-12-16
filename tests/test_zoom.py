"""Mouse wheel anchoring in the rendered (already rotated) result."""
import pytest

from photo_core import zoom_anchor, zoom_viewport


@pytest.mark.parametrize('size', [(6526,4688), (4688,6526), (11003,7017)])
@pytest.mark.parametrize('cursor', [(9,117), (141,203), (435,422), (286,362)])
def test_fit_uses_displayed_bounds_then_round_trips(size,cursor):
    canvas=(445,541)
    # The low-res preview and its resized Tk image each round their dimensions.
    fit=(9,117,.38995433789954337,0,0,1095,786)
    anchor=zoom_anchor(fit,(427,306),cursor,True)
    center=(.5,.5)
    x,y=cursor
    expected=(int((x-9+.5)*size[0]/427), int((y-117+.5)*size[1]/306))
    for zoom in (1,2,1):
        x0,y0,sx,sy,tw,th,center=zoom_viewport(size,canvas,zoom,center,anchor)
        assert (sx+(x-x0)//zoom,sy+(y-y0)//zoom)==expected
        mapping=(x0,y0,zoom,sx,sy,*size)
        anchor=zoom_anchor(mapping,(tw*zoom,th*zoom),cursor,False)
        assert zoom_viewport(size,canvas,zoom,center)==(x0,y0,sx,sy,tw,th,center)


def test_zoom_after_pan_uses_crop_offset_and_rounds_to_the_same_pixel():
    mapping=(4,4,1,3412,1111,5000,2200)
    cursor=(225,199)
    anchor=zoom_anchor(mapping,(439,543),cursor,False)
    x0,y0,sx,sy,tw,th,center=zoom_viewport(mapping[-2:],(447,551),2,(.5,.5),anchor)
    assert sx+(225-x0)//2==3412+221
    assert sy+(199-y0)//2==1111+195


def test_zoom_out_preserves_margin_and_never_samples_outside_photo():
    anchor=zoom_anchor((4,4,2,0,0,1200,500),(444,400),(421,77),False)
    assert zoom_viewport((1200,500),(452,700),1,(.4,.4),anchor)[:6]==(213,41,0,0,235,500)
    assert zoom_viewport((80,90),(452,700),2,(.5,.5))[:6]==(146,260,0,0,80,90)
    assert zoom_viewport((1200,800),(452,408),1,(1.,1.))[:6]==(4,4,978,600,222,200)


@pytest.mark.parametrize('cursor', [(1,9), (10,7), (410,55), (32,208)])
def test_canvas_margins_are_not_photo_pixels(cursor):
    assert zoom_anchor((10,8,1,150,100,900,500),(400,200),cursor,False) is None
