from pathlib import Path
import sys
import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photo_core import check_size, encode_image, export_image, load_rgb, output_size, rectify, save_encoded


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('shape',[(79,123),(79,123,3)])
def test_predictive_jpeg_exact(tmp_path,dtype,shape):
    image=np.random.default_rng(12).integers(0,np.iinfo(dtype).max+1,shape,dtype=dtype)
    path=tmp_path/'скан.jpg'
    export_image(path,image,'lossless')
    assert b'\xff\xc3' in path.read_bytes()[:48]
    assert np.array_equal(image,load_rgb(path))


def test_webp_and_standard_jpeg(tmp_path):
    image=np.random.default_rng(42).integers(0,256,(190,264,3),dtype=np.uint8)
    path=tmp_path/'фото.webp'
    export_image(path,image,'webp')
    assert np.array_equal(load_rgb(path),image)
    path=tmp_path/'фото.jpeg'
    export_image(path,image,'jpeg',quality=100)
    with Image.open(path) as jpg:
        assert JpegImagePlugin.get_sampling(jpg)==0
        assert all(max(table)==1 for table in jpg.quantization.values())


@pytest.mark.parametrize('mode,ext',[('webp','.webp'),('jpeg','.jpg')])
def test_refuse_precision_loss(tmp_path,mode,ext):
    path=tmp_path/('test'+ext)
    with pytest.raises(ValueError):
        export_image(path,np.zeros((80,80),np.uint16),mode)
    assert not path.exists()


def test_scan_resolution():
    check_size(10180,14020)
    w,h=output_size(np.float32([[0,0],[10179,0],[10179,14019],[0,14019]]))
    assert w*h>142_000_000
    with pytest.raises(ValueError):
        check_size(20000,20000)
    with pytest.raises(ValueError):
        check_size(33000,100)


def test_full_frame_preserves_pixels():
    a=np.random.default_rng(3).integers(0,256,(312,400,3),dtype=np.uint8)
    q=np.float32([[0,0],[399,0],[399,311],[0,311]])
    assert np.array_equal(rectify(a,q),a)


def test_jpeg_presets_custom_and_exact_size(tmp_path):
    image=np.random.default_rng(31).integers(0,256,(490,524,3),dtype=np.uint8)
    assert np.array_equal(encode_image(image,'jpeg'),encode_image(image,'jpeg',95))
    lengths=[]
    for q in (92,93,95,98,100):
        buf=encode_image(image,'jpeg',q)
        path=tmp_path/f'{q}.jpg'
        save_encoded(path,buf,'jpeg')
        assert path.read_bytes()==bytes(buf)
        assert path.stat().st_size==len(buf)
        with Image.open(path) as jpg:
            assert jpg.size==image.shape[1::-1] and JpegImagePlugin.get_sampling(jpg)==0
        lengths.append(len(buf))
    assert lengths==sorted(set(lengths))
    for bad in (0,101,92.5):
        with pytest.raises(ValueError):encode_image(image,'jpeg',bad)


def test_export_settings_survive_restart_and_recover_from_damage(tmp_path,monkeypatch):
    import studio_ui
    monkeypatch.setattr(studio_ui,'PREFERENCE',tmp_path/'theme.txt')
    assert studio_ui.export_preferences()==('jpeg',95)
    for mode,q in [('jpeg',91),('png',92),('lossless',99)]:
        studio_ui.remember_export(mode,q)
        assert studio_ui.export_preferences()==(mode,q)
    for raw in ['invalid','{}','{"mode":"png","quality":0}','{"mode":"fake","quality":99}']:
        (tmp_path/'export.json').write_text(raw)
        assert studio_ui.export_preferences()==('jpeg',95)
