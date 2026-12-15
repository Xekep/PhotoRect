from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

import ai_pack
import app_paths
import restoration
from photo_core import adjust_photo, recover_faded


def test_user_directories(monkeypatch,tmp_path):
    monkeypatch.setattr(Path,'home',lambda:tmp_path)
    monkeypatch.setattr(sys,'platform','win32')
    monkeypatch.setenv('LOCALAPPDATA',str(tmp_path/'local'))
    monkeypatch.setenv('APPDATA',str(tmp_path/'roaming'))
    assert app_paths.data_dir()==tmp_path/'local/PhotoRect'
    assert app_paths.config_dir()==tmp_path/'roaming/PhotoRect'
    monkeypatch.setattr(sys,'platform','linux')
    monkeypatch.setenv('XDG_DATA_HOME','relative')
    assert app_paths.data_dir()==tmp_path/'.local/share/PhotoRect'
    monkeypatch.setenv('XDG_DATA_HOME',str(tmp_path/'xdg'))
    assert app_paths.data_dir()==tmp_path/'xdg/PhotoRect'
    monkeypatch.setattr(sys,'platform','darwin')
    assert app_paths.data_dir()==tmp_path/'Library/Application Support/PhotoRect'


def test_default_package_and_legacy(monkeypatch,tmp_path):
    setting=tmp_path/'ai-path.txt'
    monkeypatch.setattr(ai_pack,'SETTING',setting)
    assert ai_pack.directory()==tmp_path/'AI'
    custom=tmp_path/'пакет'
    custom.mkdir()
    setting.write_text(str(custom),encoding='utf8')
    assert ai_pack.directory()==tmp_path/'AI'
    (custom/'.photorect').touch()
    assert ai_pack.directory()==custom


@pytest.mark.parametrize('platform,arch',[('linux','x86_64'),('linux','aarch64'),
                                           ('darwin','arm64'),('win32','AMD64')])
def test_runtime_manifest(monkeypatch,platform,arch):
    monkeypatch.setattr(sys,'platform',platform)
    monkeypatch.setattr(ai_pack.platform,'machine',lambda:arch)
    packages=ai_pack.packages('cpu')
    assert len(packages)==11
    assert all(len(bytes.fromhex(sha))==32 for _,sha in packages)
    assert any('torch-2.7.1' in url for url,_ in packages)
    assert packages[0][0].endswith('.zip' if platform=='win32' else '.tar.gz')
    if platform!='win32':
        with pytest.raises(ValueError):ai_pack.packages('cu118')


def test_project_paths(tmp_path):
    folder=tmp_path/'семья'
    folder.mkdir()
    image=folder/'фото.jpg'
    image.touch()
    project=tmp_path/'test.json'
    assert app_paths.project_reference(image,project)=='семья/фото.jpg'
    assert app_paths.resolve_reference(project,r'семья\фото.jpg')==image


@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
def test_faded_print(dtype):
    multiplier=257 if dtype==np.uint16 else 1
    base=np.tile(np.linspace(120,190,200,dtype=dtype),(180,1))
    src=np.stack([base+10,base,base-22],axis=-1)*multiplier
    out=adjust_photo(src,fade=.84)
    assert out.dtype==dtype and out.shape==src.shape
    assert np.ptp(out[:,:,1])>135*multiplier
    assert np.array_equal(adjust_photo(src,fade=0),src)
    assert np.max(out)<np.iinfo(dtype).max
    flat=np.full((140,160),128,dtype)
    assert np.array_equal(recover_faded(flat,1),flat)


def test_faint_crease_gaps_are_linked():
    gray=np.full((220,380),115,np.uint8)
    cv2.line(gray,(40,160),(340,60),158,3)
    mask=np.zeros_like(gray)
    cv2.line(mask,(40,160),(158,121),255,3)
    cv2.line(mask,(220,100),(340,60),255,3)
    traced=restoration.follow_creases(gray,mask,50)
    assert traced[110,190]!=0
    assert not restoration.follow_creases(np.full_like(gray,115),mask,50).any()


def test_protect_features_keeps_cheek(monkeypatch):
    face=np.float32([10,10,180,200,65,80,135,80,100,120,75,155,125,155])
    monkeypatch.setattr(restoration,'find_faces',lambda image,report:[face])
    mask=np.full((220,220),255,np.uint8)
    restoration.protect_faces(mask,mask,print,features=True)
    assert mask[80,65]==mask[155,95]==0
    assert mask[115,65] and mask[45,105]


def test_wide_dirt_and_fibres():
    gray=np.full((500,520),172,np.uint8)
    cv2.line(gray,(80,130),(100,150),55,9)
    cv2.line(gray,(102,115),(123,159),120,2)
    found=restoration.dust_mask(gray,50,lambda _:None)
    assert found[140,90] and found[137,112]
    assert found[200:,200:].sum()==0
