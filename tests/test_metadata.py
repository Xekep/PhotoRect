import numpy as np
import pytest
from PIL import Image, ImageCms

from photo_core import export_image, load_rgb, FORMATS


@pytest.mark.parametrize('mode',list(FORMATS))
def test_metadata(tmp_path,mode):
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    exif = Image.Exif()
    exif[274] = 6
    exif[271] = 'Scanner'
    exif[34665] = {36867:'1988:01:31 12:00:00'}
    src = tmp_path/'source.png'
    Image.new('RGB',(300,100),'orange').save(src,icc_profile=profile,exif=exif,dpi=(600,300))
    dest = tmp_path/('out'+FORMATS[mode][1])
    rgb = load_rgb(src)
    if mode in ('lossless','png','tiff'):
        rgb = rgb.astype(np.uint16)*257
    export_image(dest,rgb,mode,source=src)
    result=load_rgb(dest)
    assert result.shape==rgb.shape
    if mode!='jpeg':
        np.testing.assert_array_equal(result,rgb)
    if mode=='lossless':
        assert profile in dest.read_bytes()
        return
    with Image.open(dest) as im:
        meta = im.getexif()
        assert im.info.get('icc_profile') == profile
        assert meta.get(274,1)==1 and meta[271]=='Scanner'
        assert meta.get_ifd(34665)[36867]=='1988:01:31 12:00:00'
        assert (round(meta[282]),round(meta[283]))==(300,600)
        if mode!='webp':
            assert tuple(map(round,im.info['dpi']))==(300,600)
