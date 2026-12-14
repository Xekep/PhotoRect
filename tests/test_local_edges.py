"""Regression cases for clipped photos, neighbours, and optional restoration."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import pytest
from photo_core import inpaint_image,rectify
from border_detector import QuadProposal
from scan_edges import review_print
from two_sides import fit_two_sides
import retouch


@pytest.mark.parametrize('adjacent',[False,True])
@pytest.mark.parametrize('degrees',[-18,-4,0,3,13])
def test_crop_stays_inside_and_is_rigid(adjacent,degrees):
    a=np.radians(degrees)
    axes=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    line1=[[-180,-130],[175,-130]]
    line2=[[-200,120],[-200,-76]] if adjacent else [[190,160],[-180,160]]
    segments=np.array([line1,line2])@axes+[400,310]
    q=fit_two_sides(segments,(620,800))
    np.testing.assert_allclose(fit_two_sides(segments[::-1,::-1],(620,800)),q,atol=.001)
    flat=(q-[400,310])@axes.T
    np.testing.assert_allclose(flat[:2,1],-130,atol=.002)
    if adjacent:
        np.testing.assert_allclose(flat[[0,3],0],-200,atol=.002)
    else:
        np.testing.assert_allclose(flat[2:,1],160,atol=.002)
    assert np.min(q)>=0 and np.all(q<=[799,619])
    np.testing.assert_allclose(flat[[0,1],0],flat[[3,2],0],atol=.002)
    np.testing.assert_allclose(flat[[0,3],1],flat[[1,2],1],atol=.002)
    # Real exported pixels: circles must keep their axes.
    img=np.zeros((620,800),np.uint8)
    cv2.circle(img,(400,310),70,255,-1)
    x,y,w,h=cv2.boundingRect(np.uint8(rectify(img,q)>128))
    assert abs(w-h)<=1 and 139<=w<=142


def test_dont_extend_into_neighbour():
    bounds=np.float32([[10,20],[404,30],[405,530],[0,540]])
    q=fit_two_sides([[70,65],[310,65],[70,503],[310,503]],(700,1100),bounds)
    assert q[:,0].max()<=405
    assert q[:,0].min()<11
    with pytest.raises(ValueError):
        fit_two_sides([[50,33],[120,33],[90,90],[144,144]],(200,200))


def test_local_edges_find_paper_and_image_separately():
    image=np.full((700,1000,3),246,np.uint8)
    image[65:655,30:468]=210
    image[92:630,58:438]=56
    image[52:642,485:948]=95
    def frame(x,y,u,v):
        return QuadProposal(np.float32([[x,y],[u,y],[u,v],[x,v]]),3.,.9,'Фото на скане')
    frames=[frame(37,72,461,650),frame(485,52,947,641)]
    before=[item.corners.copy() for item in frames]
    review=review_print(image,image.shape,frames,0)
    assert len(review.options)>=3
    assert all(np.array_equal(x.corners,y) for x,y in zip(frames,before))
    assert all(item.corners[:,0].max()<485 for item in review.options)
    for expected in (frame(30,65,467,654),frame(58,92,437,629)):
        assert min(abs(p.corners-expected.corners).max() for p in review.options)<4


@pytest.mark.skipif(not retouch.available(),reason='scikit-image is optional')
@pytest.mark.parametrize('dtype',[np.uint8,np.uint16])
@pytest.mark.parametrize('rgb',[False,True])
def test_biharmonic_across_tiles(dtype,rgb):
    y,x=np.mgrid[:500,:850]
    a=(30+x/10+y/5)*(257 if dtype==np.uint16 else 1)
    base=np.rint(a).astype(dtype)
    if rgb:base=np.stack([base,base//2,base//3],axis=-1)
    mask=np.zeros(base.shape[:2],np.uint8)
    cv2.line(mask,(50,200),(799,435),255,2)
    source=base.copy()
    source[mask>0]=0
    out=inpaint_image(source,mask,method='biharmonic')
    assert out.dtype==dtype and np.array_equal(out[mask==0],source[mask==0])
    assert np.abs(out[mask>0].astype(float)-base[mask>0]).max()<4


@pytest.mark.skipif(not retouch.available(),reason='scikit-image is optional')
def test_biharmonic_rejects_broad_mask():
    source=np.zeros((400,400,3),np.uint8)
    mask=np.zeros(source.shape[:2],np.uint8)
    mask[50:350,50:350]=255
    with pytest.raises(ValueError,match='Telea'):
        inpaint_image(source,mask,method='biharmonic')


def test_hint_angles():
    from angle_hint import angle_degrees
    for angle in (32.,85.,90.,113.4,170.):
        rad=np.radians(angle)
        assert angle_degrees([10,0],[0,0],[np.cos(rad),np.sin(rad)])==pytest.approx(angle)
    assert angle_degrees([3,2],[3,2],[1,0]) is None


@pytest.mark.parametrize('turns',[0,1,2,3])
def test_camera_print_on_patterned_page(turns):
    from camera_edges import photographed_print
    page=np.full((800,600),215,np.uint8)
    page[:95]=65
    page[95:125]=140
    for y in range(195,785,36):
        for x in range(22,591,36):
            cv2.circle(page,(x,y),12,195,1)
    q=np.float32([[102,202],[450,168],[536,709],[80,733]])
    cv2.fillConvexPoly(page,np.int32(q),195)
    cv2.ellipse(page,(310,430),(115,195),10,0,360,90,-1)
    cv2.line(page,(100,500),(416,250),80,3)
    cv2.rectangle(page,(145,592),(463,687),36,-1)
    mask=np.zeros_like(page)
    cv2.fillConvexPoly(mask,np.int32(q),1)
    mask=np.rot90(mask,turns)
    result=photographed_print(np.rot90(page,turns))
    assert result is not None
    inner,outer,confidence=result
    found=np.zeros(mask.shape,np.uint8)
    cv2.fillConvexPoly(found,np.int32(outer),1)
    assert (mask & found).sum()/(mask | found).sum()>.965
    assert cv2.contourArea(inner)<cv2.contourArea(outer)


@pytest.mark.parametrize('locked',[(0,1),(2,3),(1,3),(0,2),(3,0)])
def test_slide_unlocked_side(locked):
    from two_sides import align_frame,resize_side
    q=np.float32([[85,37],[365,64],[334,380],[55,350]])
    rect=align_frame(q,locked,(450,480))
    for i in set(range(4))-set(locked):
        a,b=rect[i],rect[(i+1)%4]
        inward=np.array([a[1]-b[1],b[0]-a[0]])
        inward/=np.linalg.norm(inward)
        for distance in (24,-23,-1500,3000):
            result=resize_side(rect,i,distance*inward,(450,480))
            assert np.all(result>=-.001) and np.all(result<=[479.001,449.001])
            for j in locked:
                edge=rect[(j+1)%4]-rect[j]
                normal=np.array([-edge[1],edge[0]])/np.linalg.norm(edge)
                assert np.max(abs((result[[j,(j+1)%4]]-rect[j])@normal))<.001
            sides=np.roll(result,-1,axis=0)-result
            assert np.min(np.linalg.norm(sides,axis=1))>15.99
            assert abs(np.dot(sides[0],sides[1]))<.06
            if abs(distance)<25:
                np.testing.assert_allclose(result[i]-rect[i],distance*inward,atol=.001)


def test_suggest_only_reliable_edges():
    from two_sides import suggest_pair,align_frame
    q=np.float32([[41,42],[260,42],[270,300],[41,274]])
    assert set(suggest_pair(q,(420,360)))=={0,3}
    q=np.float32([[0,0],[359,0],[359,419],[0,419]])
    assert suggest_pair(q,(420,360)) is None
    q=np.float32([[20,60],[245,26],[300,271],[28,337]])
    with pytest.raises(ValueError):
        align_frame(q,(1,3),(420,360))


def test_slide_to_the_scan_boundary_and_back():
    from two_sides import resize_side
    rect=np.float32([[10,10],[210,10],[210,400],[10,400]])
    expanded=resize_side(rect,1,[1000.,0],(680,800))
    assert np.all(expanded[[1,2],0]==799)
    restored=resize_side(expanded,1,[-589.,0],(680,800))
    np.testing.assert_array_equal(restored,rect)


@pytest.mark.parametrize('mirror',[False,True])
def test_corner_slides_along_scan_while_dragging_bottom(mirror):
    # Left or right bottom corner on the scanner wall at the start of a drag.
    from two_sides import resize_side
    frame=np.float32([[8,10],[808,26],[800,426],[0,410]])
    locked=(0,1)
    if mirror:
        frame=frame[[1,0,3,2]]
        frame[:,0]=900-frame[:,0]
        locked=(0,3)
    result=resize_side(frame,2,[0,150],(730,901),locked=locked)
    assert np.min(result[2:,1]-frame[2:,1])>149
    assert abs(result[2 if mirror else 3,0]-(900 if mirror else 0))<.001
    fixed=0 if mirror else 1
    np.testing.assert_array_equal(frame[fixed],result[fixed])
    edges=np.roll(result,-1,axis=0)-result
    assert abs(edges[0]@edges[1])<.05
    np.testing.assert_allclose(edges[0],-edges[2],atol=.001)
    stop=resize_side(frame,2,[0,1400],(730,901),locked=locked)
    assert stop[:,1].max()==729
    # Opposite reference edges must never be shifted.
    opposite=resize_side(frame,2,[0,150],(730,901),locked=(1,3))
    np.testing.assert_allclose(opposite,frame,atol=.001)
