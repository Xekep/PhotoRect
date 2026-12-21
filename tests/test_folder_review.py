import numpy as np
import pytest

import app_paths
import folder_review as review
import photo_core as pc
from border_detector import QuadProposal


@pytest.fixture
def scan(tmp_path, monkeypatch):
    monkeypatch.setattr(app_paths,'data_dir',lambda:tmp_path/'profile')
    path=tmp_path/'фото 2.png'
    pc.save_lossless(path,np.full((80,140,3),80,np.uint8))
    return path


def single():
    return dict(version=2,color_mode="color",scan_index=0,scan_frames=[],result_turns=1,brightness=10,
                quad_normalized=[[0,0],[139/140,0],[139/140,79/80],[0,79/80]])


def save(scan, project, states=None):
    review.save_review(scan,review.signature(scan),states or ['ready'],[['200%',[.4,.6]]] * len(states or ['ready']),project)


def test_folder_natural_order_and_no_recursion(scan):
    ten=scan.with_name('фото 10.JPG')
    ten.touch()
    (scan.parent/'other.json').touch()
    (scan.parent/'sub').mkdir()
    (scan.parent/'sub/test.jpg').touch()
    assert review.scan_files(scan.parent)==[scan,ten]
    (scan.parent/'empty').mkdir()
    with pytest.raises(ValueError):
        review.open_scans(scan.parent/'empty')


def test_order_pending_wrap_skip_bad_file(scan):
    scans=[review.Scan(scan,['work','ready']),review.Scan(scan,[],error='broken'),
           review.Scan(scan,['skip','check']),review.Scan(scan,[])]
    assert review.next_pending(scans,0,1)==(2,1)
    assert review.next_pending(scans,2,1)==(3,0)
    assert review.next_pending(scans,3,0)==(0,0)
    scans[0].states[0]='ready'
    scans[2].states[1]='skip'
    assert review.next_pending(scans,3,0) is None


def test_one_print_can_have_many_proposals():
    q=np.zeros((4,2),np.float32)
    item=QuadProposal(q,3,.8,'Контур')
    assert review.initial_states([item,item])==['new']
    assert review.initial_states([])==['check']
    item=QuadProposal(q,3,.8,'Фото на скане',original=q)
    assert review.initial_states([item,item])==['check','check']


def test_restore_arrays_without_pickle(scan):
    image=pc.load_rgb(scan)
    mask=np.ones((80,140),np.uint8)
    project=single()
    project.update(_mask=mask,_glare=(image,mask),auto_approved=True)
    save(scan,project)
    info,data=review.load_review(scan,review.signature(scan))
    assert info['views']==[['200%',[.4,.6]]]
    np.testing.assert_array_equal(data['_mask'],mask)
    np.testing.assert_array_equal(data['_glare'][0],image)
    np.testing.assert_array_equal(data['_glare'][1],mask)
    assert review.summary(scan)[0]==['ready']


def test_changed_source_rejects_old_approvals(scan,tmp_path):
    save(scan,single())
    pc.save_lossless(scan,np.full((100,150,3),70,np.uint8))
    assert review.summary(scan)==([],0)
    assert review.load_review(scan,review.signature(scan)) is None
    with pytest.raises(ValueError,match='изменились'):
        review.export_ready([(scan,['ready'])],tmp_path,'png',95,lambda _:None)


def test_preserve_last_good_file_on_error(scan,monkeypatch):
    save(scan,single())
    project=scan.with_suffix('.json')
    pc.save_project(project,single())
    def fail(*args):
        raise OSError('disk full')
    monkeypatch.setattr(review.os,'replace',fail)
    with pytest.raises(OSError):
        save(scan,single(),['skip'])
    with pytest.raises(OSError):
        pc.save_project(project,dict(version=2))
    assert pc.load_project(project)==single()
    assert review.summary(scan)[0]==['ready']
    assert len(list(review.cache_file(scan).parent.iterdir()))==1


def test_ready_export_reuses_current_image_only_while_stamp_matches(scan,tmp_path,monkeypatch):
    import ai_pack
    import photo_jobs
    from unittest.mock import Mock
    project=dict(single(),noise=35)
    save(scan,project)
    src,_,(q,_,_,_)=photo_jobs.read_source(scan,lambda _:None,project)
    current=photo_jobs.RenderPlan(src,q,None,None,(False,1,0,0,0),None,[],None,'telea',2.2,noise=35)
    infer=Mock(side_effect=lambda key,image,report:image+20)
    monkeypatch.setattr(ai_pack,'infer',infer)
    current.repaired(lambda _:None)
    cache=review.ActiveFrame(scan,review.signature(scan),0,current)
    review.export_ready([(scan,['ready'])],tmp_path,'png',95,lambda _:None,cached=cache)
    infer.assert_called_once()
    assert pc.load_rgb(tmp_path/'фото 2_01.png').mean()==97
    pc.save_lossless(scan,np.full((100,150,3),110,np.uint8))
    save(scan,project)
    review.export_ready([(scan,['ready'])],tmp_path,'png',95,lambda _:None,cached=cache)
    assert infer.call_count==2
    assert pc.load_rgb(tmp_path/'фото 2_01_2.png').mean()==127


def test_export_ready_only_and_keep_existing_files(scan,tmp_path):
    save(scan,single())
    out=tmp_path/'done'
    out.mkdir()
    dest=out/'фото 2_01.png'
    dest.write_bytes(b'prior')
    count=review.export_ready([(scan,['ready'])],out,'png',95,lambda _:None)
    assert count==1 and dest.read_bytes()==b'prior'
    image=pc.load_rgb(out/'фото 2_01_2.png')
    assert image.shape==(140,80,3)
    assert image.mean()>80
    with pytest.raises(ValueError,match='изменились'):
        review.export_ready([(scan,['skip'])],out,'png',95,lambda _:None)


def test_queue_checks_depth_and_only_approved_models(scan):
    project=single()
    project.update(review_depth=16,face_strength=50,scan_strength=60,scan_frames=[
        {'turns':0}, {'turns':0,'edits':{'upscale':True}}])
    save(scan,project,['ready','work'])
    selected=[(scan,['ready','work'])]
    assert review.check_export(selected,'png')=={'gfpgan','noise'}
    with pytest.raises(ValueError,match='16 бит'):
        review.check_export(selected,'jpeg')


def test_preserve_other_candidates():
    q=np.arange(8,dtype=np.float32).reshape(4,2)
    items=[QuadProposal(q,1.3,.75,'Контур',original=q+2),QuadProposal(q+3,1.4,.7,'Бумага')]
    first,second=review.unpack_candidates(review.pack_candidates(items))
    np.testing.assert_array_equal(first.original,q+2)
    np.testing.assert_array_equal(second.corners,q+3)
    assert second.original is None
