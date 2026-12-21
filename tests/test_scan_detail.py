import numpy as np
import pytest

import ai_pack
import photo_core
import restoration
from photo_jobs import finish_options


def test_legacy_and_disabled(monkeypatch):
    def fail(*args):
        pytest.fail("Unexpected AI call")
    monkeypatch.setattr(ai_pack, 'infer', fail)
    image = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert restoration.finish_image(image, *finish_options({}), fail) is image
    assert restoration.scan_detail(image, 0, fail) is image
    flat = np.full_like(image, 95)
    assert restoration.scan_detail(flat, 70, fail) is flat
    options = finish_options(dict(scan_strength=51))
    assert options.models() == {'noise'}
    assert ai_pack.missing_extras(options.models()) == []


@pytest.mark.parametrize('level', [-1, True, 1.3, 101, '5'])
def test_invalid_detail(level):
    with pytest.raises(ValueError, match='Детали скана'):
        photo_core.validate_project(dict(version=2, scan_strength=level))


@pytest.mark.parametrize('dtype', [np.uint8, np.uint16])
@pytest.mark.parametrize('rgb', [True, False])
def test_detail_transfer(monkeypatch, dtype, rgb):
    # A row-invariant signal must stay continuous across the 256-row boundaries.
    scale = np.iinfo(dtype).max // 255
    gray = np.tile(np.linspace(32, 184, 2120, dtype=np.float32), (515, 1))
    src = np.stack([gray+9, gray, gray-7], axis=2) if rgb else gray
    src = src.astype(dtype) * scale
    original = src.copy()
    def predict(mode, small, report):
        assert mode == 'noise' and small.shape[1] == 1856
        return small
    monkeypatch.setattr(ai_pack, 'infer', predict)
    full = restoration.scan_detail(src, 100, lambda _: None)
    half = restoration.scan_detail(src, 50, lambda _: None)
    assert full.dtype == dtype and full.shape == src.shape
    assert np.mean(np.abs(full.astype(float)-src)) > scale
    np.testing.assert_array_equal(src, original)
    np.testing.assert_allclose(half, (src.astype(float)+full)/2, atol=1)
    np.testing.assert_allclose(full[255], full[256], atol=1)
    np.testing.assert_allclose(full[511], full[512], atol=1)
    if rgb:
        np.testing.assert_allclose(full[..., 0].astype(float)-full[..., 2], 16*scale, atol=1)
