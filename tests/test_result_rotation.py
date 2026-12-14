"""Orientation belongs to the output, including cropped zoom and brush coordinates."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from photo_core import export_image, load_rgb, result_viewport, rotate_point, rotate_result


@pytest.mark.parametrize('turns', [0, 1, -1, 2])
def test_rotated_viewport_and_brush(turns):
    image = np.arange(63*98, dtype=np.uint16).reshape(63,98)
    rotated = rotate_result(image,turns)
    assert np.shares_memory(image,rotated)
    x,y,width,height = result_viewport(image.shape,(8,7,30,25),turns)
    cropped = rotate_result(image[y:y+height,x:x+width],turns)
    np.testing.assert_array_equal(cropped,rotated[7:32,8:38])
    pt = [16/97,28/62]
    u,v = rotate_point(pt,turns)
    h,w = rotated.shape
    assert rotated[round(v*(h-1)),round(u*(w-1))]==image[28,16]
    np.testing.assert_allclose(rotate_point([u,v],-turns),pt)


@pytest.mark.parametrize('mode,ext',[('lossless','jpg'),('png','png'),('tiff','tif'),('webp','webp')])
def test_rotated_lossless_export(mode,ext,tmp_path):
    image = np.random.default_rng(11).integers(0,256,size=(87,125,3),dtype=np.uint8)
    output = tmp_path / ('output.'+ext)
    export_image(output,rotate_result(image,-1),mode)
    np.testing.assert_array_equal(load_rgb(output),np.rot90(image,-1))
