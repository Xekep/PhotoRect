import cv2
import numpy as np
import pytest

import photo_core as pc
from border_detector import QuadProposal
from frame_geometry import reframe
from photo_jobs import render_frame, encode_masks, decode_mask
from scan_auto import clipped_rectangle, face_turns, initial_frames, initial_turns
from two_sides import pair_error


def test_clipped_corner_uses_real_pixel_aspect_and_stops_at_bed():
    gray = np.full((680,1000),245,np.uint8)
    cv2.fillConvexPoly(gray,np.int32([[90,50],[1100,130],[1040,810],[30,730]]),110)
    q = np.float32([[90,50],[999,122],[999,679],[34,679]])
    rect = clipped_rectangle(q,gray,(7103,10455))
    native = rect * np.array([10454/999,7102/679])
    assert max(pair_error(native,i,(i+1)%4) for i in range(4)) < .001
    assert np.linalg.norm(rect[0]-q[0]) < 1
    assert np.all(rect>=0) and np.all(rect<=[999,679])
    assert rect[1,0] == pytest.approx(999,abs=.02)
    assert rect[2,1] == pytest.approx(679,abs=.02)
    assert clipped_rectangle(q,np.zeros_like(gray),gray.shape) is None


def test_clipped_group_keeps_neighbour_and_manual_fallback():
    gray = np.full((1000,1000),245,np.uint8)
    upper = np.float32([[0,2],[810,32],[794,481],[0,444]])
    lower = np.float32([[110,534],[836,545],[830,931],[112,926]])
    frames = [QuadProposal(q,3.,.85,'Фото на скане') for q in (upper,lower)]
    for q in (upper,lower):
        cv2.fillConvexPoly(gray,np.int32(q),100)
    a,b = initial_frames(gray,frames,gray.shape)
    np.testing.assert_array_equal(a.original,upper)
    np.testing.assert_array_equal(b.corners,lower)
    assert max(pair_error(a.corners,i,(i+1)%4) for i in range(4)) < .001
    assert cv2.intersectConvexConvex(a.corners,b.corners)[0]==0


def test_preserve_perspective_and_curved_prints():
    gray=np.full((880,1260),230,np.uint8)
    q=np.float32([[145,120],[1100,158],[1000,765],[105,711]])
    cv2.fillConvexPoly(gray,np.int32(q),78)
    for origin in ('Телефон · без фона','Фото на скане','Контур'):
        proposal=QuadProposal(q,3.,.9,origin)
        assert initial_frames(gray,[proposal],gray.shape)[0] is proposal
    q[0,0]=0
    for origin,curves in [('Телефон · край бумаги',None),('Бумага/фон',pc.straight_curves(q))]:
        proposal=QuadProposal(q,3.,.9,origin,curves)
        assert initial_frames(gray,[proposal],gray.shape)[0] is proposal


@pytest.mark.parametrize('scores,turns',[
    ([.91,0,0,0],0), ([0,.92,0,.61],1), ([0,0,.91,0],2), ([0,.71,0,.95],3),
    ([.84,.88,0,0],0), ([0,0,0,.70],0), ([0,0,0,0],0)
])
def test_turns_require_a_clear_winner(scores,turns):
    sequence=iter(scores)
    class Detector:
        def setInputSize(self,size):
            self.size=size

        def detect(self,image):
            assert image.shape[1::-1]==self.size and image.dtype==np.uint8
            score=next(sequence)
            return 1,np.float32([[1,1,31,39,8,10,24,10,16,18,9,27,23,27,score]]) if score else None
    assert face_turns(Detector(),np.zeros((120,180),np.uint16))==turns


def test_no_model_never_blocks_opening(tmp_path,monkeypatch):
    monkeypatch.setattr('ai_pack.directory',lambda:tmp_path)
    assert initial_turns(np.zeros((100,100),np.uint8),[],pytest.fail)=={}


def test_local_edits_follow_reframing_without_modifying_undo():
    before=np.float32([[0,0],[200,0],[200,100],[0,100]])
    after=np.float32([[40,0],[200,0],[200,100],[40,100]])
    mask=np.zeros((101,201),np.uint8)
    mask[50,120]=255
    edits=dict(strokes=[dict(kind='clone',points=[[.6,.5]],source=[.4,.3])],
               light={'brush':[dict(points=[[.6,.5]])]},_mask=mask,_glare=None,
               face_levels=[[.5,.4,50]])
    out=reframe(edits,before,after,(161,101),1)
    assert out['_mask'][50,80]==255 and mask[50,120]==255
    np.testing.assert_allclose(out['strokes'][0]['points'],[[.5,.5]])
    np.testing.assert_allclose(out['strokes'][0]['source'],[.25,.3])
    np.testing.assert_allclose(out['light']['brush'][0]['points'],[[.5,.5]])
    np.testing.assert_allclose(out['face_levels'],[[.5,.5,50]])
    assert edits['strokes'][0]['points']==[[.6,.5]]


def test_frame_export_uses_only_its_own_applied_settings(monkeypatch):
    src=np.random.default_rng(1).integers(0,255,(240,360,3),dtype=np.uint8)
    q=np.float32([[0,0],[359,0],[359,239],[0,239]])
    frame=QuadProposal(q,3,.85,'Фото на скане')
    mask=np.zeros(src.shape[:2],np.uint8)
    mask[70:90,50:65]=255
    log=[]
    def denoise(im,amount,report):
        np.testing.assert_array_equal(im,src)
        log.append(amount)
        return im
    def finish(im,faces,color,upscale,scan_strength,report):
        log.append((faces,color,upscale,scan_strength))
        return im
    monkeypatch.setattr('restoration.denoise',denoise)
    monkeypatch.setattr('restoration.finish_image',finish)
    edits=dict(color_mode='film',brightness=5,_mask=mask,auto_approved=False,noise=20,
               face_strength=22,colorize=False,upscale=True,scan_strength=62)
    result=render_frame(src,frame,1,1,edits,lambda _:None)
    assert log==[100,(22,False,True,62)]
    np.testing.assert_array_equal(result,np.rot90(pc.adjust_photo(src,'film',brightness=5)))
    edits['auto_approved']=True
    applied=render_frame(src,frame,1,1,edits,lambda _:None)
    assert not np.array_equal(result,applied)
    np.testing.assert_array_equal(render_frame(src,frame,1,0,{},lambda _:None),src)
    assert len(log)==4


def test_validate_and_roundtrip_inactive_mask(tmp_path):
    path=tmp_path/'test.photorect.json'
    mask=np.eye(60,dtype=np.uint8)*255
    frame={'edits':dict(_mask=mask,auto_approved=True,color_mode='contrast')}
    data=dict(version=2,scan_frames=[frame])
    encode_masks(data,lambda _:None)
    pc.save_project(path,data)
    loaded=pc.load_project(path)['scan_frames'][0]['edits']
    decode_mask(loaded)
    np.testing.assert_array_equal(loaded['_mask'],mask)
    frame['edits']['color_mode']='invalid'
    pc.save_project(path,data)
    with pytest.raises(ValueError):
        pc.load_project(path)
