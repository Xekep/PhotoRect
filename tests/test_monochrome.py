import cv2
import numpy as np
import pytest

import photo_core as pc
from monochrome import BANDS, COLOR_MODES, MonoSettings, convert_color


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_profiles_and_original(dtype):
    limit = np.iinfo(dtype).max
    ramp = np.linspace(0, limit, 1024, dtype=dtype)[None, :]
    rgb = np.repeat(ramp[..., None], 3, axis=2)
    rgb[0, 3] = [0, limit, 0]
    original = rgb.copy()
    standard = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    np.testing.assert_array_equal(pc.adjust_photo(rgb, True), standard)
    np.testing.assert_array_equal(pc.adjust_photo(rgb, False), original)
    looks = set()
    for mode in COLOR_MODES:
        if mode == 'color':
            continue
        result = pc.adjust_photo(rgb, mode)
        assert result.shape == ramp.shape and result.dtype == dtype
        looks.add(result.tobytes())
        np.testing.assert_array_equal(convert_color(rgb, MonoSettings(mode, 0)), standard)
        gray = convert_color(ramp, mode)
        assert gray.dtype == dtype and np.all(gray[:, 1:] >= gray[:, :-1])
        if dtype == np.uint16:
            assert np.unique(gray).size > 256
        np.testing.assert_array_equal(convert_color(ramp, MonoSettings(mode, 100, (80,)*8)), gray)
    assert len(looks) == 8
    np.testing.assert_array_equal(original, rgb)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_scan_rejects_single_channel_spikes_across_strip_boundary(dtype):
    limit = np.iinfo(dtype).max
    gray = np.arange(129, dtype=dtype)[:, None]*(limit//130)
    rgb = np.repeat(gray[..., None], 3, axis=2)
    for channel in range(3):
        damaged = rgb.copy()
        damaged[::2, :, channel] = limit
        damaged[1::2, :, channel] = 0
        np.testing.assert_array_equal(convert_color(damaged, 'scan'), gray)


def test_hue_bands_are_selective_and_circular():
    hsv = np.float32([[[h, .5, .7] for _, h, _ in BANDS] + [[359.9, .5, .7], [0, 0, .7]]])
    rgb = np.rint(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)*65535).astype(np.uint16)
    ref = convert_color(rgb, 'neutral')[0].astype(int)
    for i in range(8):
        for value in (-50, 50):
            mix = tuple(value if j == i else 0 for j in range(8))
            gray = convert_color(rgb, MonoSettings('neutral', 100, mix))[0]
            delta = gray - ref
            assert delta[i]*value > 0
            assert np.max(np.abs(np.delete(delta[:8], i))) <= 1
            assert delta[-1] == 0
            assert abs(delta[-2] - delta[0]) <= 1


@pytest.mark.parametrize('mode', pc.FORMATS)
def test_monochrome_export_has_no_color(tmp_path, mode):
    rgb = np.random.default_rng(1).integers(0, 256, (132, 97, 3), dtype=np.uint8)
    gray = pc.adjust_photo(rgb, MonoSettings('film', 65, (13,)*8))
    path = tmp_path / ('bw'+pc.FORMATS[mode][1])
    pc.export_image(path, gray, mode)
    decoded = pc.load_rgb(path)
    if decoded.ndim == 3:
        np.testing.assert_array_equal(decoded, np.repeat(decoded[..., :1], 3, axis=2))
        decoded = decoded[..., 0]
    if mode != 'jpeg':
        np.testing.assert_array_equal(decoded, gray)


def test_legacy_projects():
    assert MonoSettings.from_project({'gray': True}) == MonoSettings('neutral')
    assert MonoSettings.from_project({'gray': False}) == MonoSettings('color')


@pytest.mark.parametrize('bad', [
    {'color_mode': 'unknown'}, {'bw_mix': [0]*7}, {'bw_mix': [101]*8},
    {'bw_strength': True}, {'bw_strength': -1}, {'bw_strength': 101},
])
def test_invalid_profile(tmp_path, bad):
    path = tmp_path / 'test.json'
    pc.save_project(path, {'version': 2, **bad})
    with pytest.raises(ValueError):
        pc.load_project(path)
