"""Geometry-only proposals for photographed paper prints (OpenCV, no AI).

Candidates originate independently from segmented silhouettes and line geometry.
They are ranked using true boundary contrast and *outside* texture rather than
Canny hits alone. Low-confidence suggestions are reported, not asserted as truth.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import cv2
import numpy as np


@dataclass
class QuadProposal:
    corners: np.ndarray
    score: float
    evidence: float
    origin: str
    curves: np.ndarray | None = None
    original: np.ndarray | None = None  # outline before automatic scan deskew


def _order(points):
    p = np.asarray(points, np.float32).reshape(4, 2)
    center = p.mean(axis=0)
    p = p[np.argsort(np.arctan2(p[:,1]-center[1], p[:,0]-center[0]))]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    if p[1,0] < p[3,0]:
        p = p[[0,3,2,1]]
    return p


def _angle_distance(a, b):
    return abs((a-b+np.pi/2) % np.pi - np.pi/2)


def _valid(q, shape):
    h, w = shape
    if not np.isfinite(q).all() or not cv2.isContourConvex(q):
        return False
    area = cv2.contourArea(q)
    if not (.10*w*h < area < .99*w*h):
        return False
    lengths = np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
    if lengths.min() < .17*min(h,w):
        return False
    if min(np.linalg.norm(q[0]-q[2]),np.linalg.norm(q[1]-q[3])) < .2*min(h,w):
        return False
    if ((q[:,0] < -w*.015).any() or (q[:,0] > w*1.015).any() or
            (q[:,1] < -h*.015).any() or (q[:,1] > h*1.015).any()):
        return False
    return True


def _contours(gray, candidates):
    h,w=gray.shape
    smooth=cv2.GaussianBlur(gray,(5,5),0)
    clahe=cv2.createCLAHE(clipLimit=2,tileGridSize=(8,8)).apply(smooth)
    images=[]
    for src in (smooth,clahe):
        for a,b in ((18,55),(35,110),(65,170)):
            images.append(cv2.Canny(src,a,b))
        # Thresholding can recover boundaries with almost no detectable edge.
        _,th=cv2.threshold(src,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        images.append(th)
    # Corner-based and border-based neutral background models.
    bw=max(2,round(min(h,w)*.025))
    border=np.concatenate([gray[:bw].ravel(),gray[-bw:].ravel(),
                           gray[:,:bw].ravel(),gray[:,-bw:].ravel()])
    bg=int(np.median(border))
    diff=cv2.absdiff(smooth,np.full_like(smooth,bg))
    _,th=cv2.threshold(diff,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    images.append(th)
    if bw > 3:
        corners=np.concatenate([gray[:bw,:bw].ravel(),gray[:bw,-bw:].ravel(),
                                gray[-bw:,:bw].ravel(),gray[-bw:,-bw:].ravel()])
        bg=int(np.median(corners))
        diff=cv2.absdiff(smooth,np.full_like(smooth,bg))
        _,th=cv2.threshold(diff,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        images.append(th)
    # More closing joins short border gaps (traces inside are penalised in ranking).
    for m in images:
        for kernel in (3,9,17):
            closed=cv2.morphologyEx(m,cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_RECT,(kernel,kernel)))
            cnts,_=cv2.findContours(closed,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for cnt in sorted(cnts,key=cv2.contourArea,reverse=True)[:28]:
                share=cv2.contourArea(cnt)/(w*h)
                if not .085 < share < .995:
                    continue
                for c in (cnt,cv2.convexHull(cnt)):
                    length=cv2.arcLength(c,True)
                    for eps in (.012,.022,.035,.055):
                        a=cv2.approxPolyDP(c,eps*length,True)
                        if len(a)==4:
                            candidates.append((_order(a.reshape(4,2)),'Контур'))
                    # Some damaged rectangles appear as 5-8-sided contours.
                    # minAreaRect supplies a fallback, if it fits the silhouette.
                    if len(cnt)>20 and share>.20:
                        rect=cv2.boxPoints(cv2.minAreaRect(c))
                        candidates.append((_order(rect),'Ориентированный прямоугольник'))


def _intersect(l1,l2):
    a,b,c=l1
    d,e,f=l2
    det=a*e-b*d
    if abs(det)<.13:
        return None
    return np.array([(b*f-c*e)/det,(c*d-a*f)/det],np.float32)


def _choose_lines(segments, group_angle, center, min_size, limit=9):
    """Collect distinct strong supports from both ends of a normal axis."""
    n=np.array([-np.sin(group_angle),np.cos(group_angle)],np.float32)
    lines=[]
    for x1,y1,x2,y2,length,angle in segments:
        if _angle_distance(angle,group_angle) > np.deg2rad(27):
            continue
        a,b=np.array([-np.sin(angle),np.cos(angle)],np.float32)
        # Fix normal orientation against the group reference.
        if a*n[0]+b*n[1] < 0:
            a,b=-a,-b
        c=-(a*x1+b*y1)
        offset=np.dot((np.array([(x1+x2)/2,(y1+y2)/2])-center),n)
        lines.append((float(offset),float(length),np.array([a,b,c]),float(angle)))
    lines.sort(key=lambda z:z[1],reverse=True)
    # Remove near-duplicate physical lines, not only segments.
    chosen=[]
    for line in lines:
        if any(abs(line[0]-r[0])<max(7,min_size*.018) and
               _angle_distance(line[3],r[3])<np.deg2rad(8) for r in chosen):
            continue
        chosen.append(line)
        if len(chosen)>=limit*3:
            break
    if len(chosen)<=limit:
        return chosen
    # Keep coverage across the image, not only the strongest interior linework.
    chosen.sort(key=lambda x:x[0])
    spaced=[]
    for i in np.linspace(0,len(chosen)-1,limit).round().astype(int):
        spaced.append(chosen[i])
    return spaced


def _line_quads(gray,candidates):
    h,w=gray.shape
    sm=cv2.GaussianBlur(gray,(5,5),0)
    enhanced=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8)).apply(sm)
    segments=[]
    lsd=cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    for arr in (sm,enhanced):
        found=lsd.detect(arr)[0]
        if found is None:
            continue
        for p in found.reshape(-1,4):
            x1,y1,x2,y2=map(float,p)
            length=math.hypot(x2-x1,y2-y1)
            if length < .14*min(h,w):
                continue
            a=math.atan2(y2-y1,x2-x1)%np.pi
            segments.append((x1,y1,x2,y2,length,a))
    # Also include Hough segments: useful for broken, ragged print borders.
    edges=cv2.Canny(sm,25,90)
    hough=cv2.HoughLinesP(edges,1,np.pi/360,threshold=max(30,round(min(h,w)*.06)),
                          minLineLength=round(min(h,w)*.18),
                          maxLineGap=round(min(h,w)*.055))
    for p in ([] if hough is None else hough):
        x1,y1,x2,y2=map(float,p[0]);length=math.hypot(x2-x1,y2-y1)
        segments.append((x1,y1,x2,y2,length,math.atan2(y2-y1,x2-x1)%np.pi))
    if len(segments)<4:
        return
    segments.sort(key=lambda p:p[4],reverse=True)
    segments=segments[:260]
    # Dominant axes, invariant to 90-degree turns.
    bins=90
    votes=np.zeros(bins,np.float64)
    for seg in segments:
        ix=round((seg[5] % (np.pi/2))/(np.pi/2)*bins) % bins
        votes[ix]+=min(seg[4],min(w,h))*min(seg[4],min(w,h))**.4
    kernel=np.array([1,2,4,6,4,2,1],np.float64);kernel/=kernel.sum()
    padded=np.pad(votes,(3,3),mode='wrap')
    smvotes=np.convolve(padded,kernel,mode='valid')
    peaks=[]
    for idx in np.argsort(smvotes)[::-1]:
        if all(min(abs(int(idx)-n),bins-abs(int(idx)-n))>10 for n in peaks):
            peaks.append(int(idx))
        if len(peaks)>=3:break
    center=np.array([w/2,h/2])
    for ix in peaks:
        theta=(ix+.5)*np.pi/(2*bins)
        left=_choose_lines(segments,theta,center,min(h,w))
        right=_choose_lines(segments,theta+np.pi/2,center,min(h,w))
        if len(left)<2 or len(right)<2:
            continue
        for i in range(len(left)):
            for j in range(i+1,len(left)):
                a,b=left[i],left[j]
                if abs(a[0]-b[0])<min(h,w)*.20:
                    continue
                for k in range(len(right)):
                    for l in range(k+1,len(right)):
                        c,d=right[k],right[l]
                        if abs(c[0]-d[0])<min(h,w)*.20:
                            continue
                        q=[_intersect(x,y) for x,y in ((a[2],c[2]),(b[2],c[2]),
                                                              (b[2],d[2]),(a[2],d[2]))]
                        if any(p is None for p in q):
                            continue
                        candidate=_order(np.array(q,np.float32))
                        if _valid(candidate,(h,w)):
                            candidates.append((candidate,'Прямые края'))


def _sample_field(field,x,y):
    h,w=field.shape
    xi=np.clip(np.rint(x).astype(np.int32),0,w-1)
    yi=np.clip(np.rint(y).astype(np.int32),0,h-1)
    return field[yi,xi].astype(np.float32)


def _rank(gray,candidates,maximum=5):
    h,w=gray.shape
    blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,28,100)
    dist=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    gradx=cv2.Sobel(blur,cv2.CV_32F,1,0,ksize=3)
    grady=cv2.Sobel(blur,cv2.CV_32F,0,1,ksize=3)
    mag=cv2.magnitude(gradx,grady)
    # A broad smooth view detects contrast of real photo area vs exterior.
    low=cv2.GaussianBlur(gray,(0,0),sigmaX=3,sigmaY=3)
    sep=max(4.,min(h,w)*.011)
    evaluated=[]
    unique={}
    for q,origin in candidates:
        if _valid(q,(h,w)):
            unique.setdefault(tuple(np.rint(q.ravel()/6)),(q,origin))
    # Score all four edges in batches. Per-line percentile calls dominated UI latency.
    items=list(unique.values())
    t=np.linspace(.08,.92,64,dtype=np.float32)[None,None,:,None]
    for start in range(0,len(items),128):
        batch=items[start:start+128]
        quad=np.stack([q for q,_ in batch])
        v=np.roll(quad,-1,axis=1)-quad
        length=np.linalg.norm(v,axis=2)
        inside=v[:,:,::-1]*np.float32([-1,1])/length[:,:,None]
        xy=quad[:,:,None,:]+v[:,:,None,:]*t
        inner=xy+inside[:,:,None,:]*sep
        outer=xy-inside[:,:,None,:]*sep
        def sample(field,pts):
            return _sample_field(field,pts[...,0],pts[...,1])
        difference=np.abs(sample(low,inner)-sample(low,outer))
        contrast=np.minimum(1,np.percentile(difference,60,axis=2)/75).mean(axis=1)
        hit=np.exp(-(sample(dist,xy)/max(2.,sep*.58))**2)
        aligned=np.abs(sample(gradx,xy)*inside[:,:,0,None]+sample(grady,xy)*inside[:,:,1,None])
        support=(.56*hit+.44*np.minimum(aligned/105,1)).mean(axis=2)
        i=np.median(sample(mag,inner),axis=2)
        o=np.median(sample(mag,outer),axis=2)
        homogeneous=np.maximum(0,(i-o)/(i+o+12)).mean(axis=1)
        coverage=np.minimum(np.sort(support,axis=1)[:,:2].mean(axis=1)*1.3,1.)
        strength=support.mean(axis=1)
        scores=1.65*strength+.70*contrast+.58*homogeneous+.55*coverage
        evidence=.52*strength+.28*contrast+.20*homogeneous
        for j,(q,origin) in enumerate(batch):
            ratio=length[j,0]/length[j,1]
            penalty=max(0,math.log(max(1.,max(ratio,1/ratio)/3.8)))*.3
            score=scores[j]+.5*math.sqrt(cv2.contourArea(q)/(w*h))-penalty
            evaluated.append(QuadProposal(q,float(score),float(evidence[j]),origin))
    evaluated.sort(key=lambda p:p.score,reverse=True)
    # Weak edges are easily outvoted by long interior artwork lines. Prefer a
    # large silhouette, while clearly signalling low confidence to the user.
    if evaluated and evaluated[0].score < 1.5:
        outlines=[p for p in evaluated if p.origin=='Контур' and
                  cv2.contourArea(p.corners)/(w*h) > .20]
        if outlines:
            threshold=max(p.score for p in outlines)-.15
            likely=max((p for p in outlines if p.score>=threshold),
                       key=lambda p:cv2.contourArea(p.corners))
            evaluated=[likely]+[p for p in evaluated if p is not likely]
    # If an inner decorative border scores slightly higher than the print's edge,
    # prefer a clearly supported enclosing boundary. This is a conservative
    # containment correction, not a blanket "choose largest" heuristic.
    if (evaluated and evaluated[0].evidence >= .42 and
            cv2.contourArea(evaluated[0].corners)/(h*w) < .46):
        leader = evaluated[0]
        leader_area = cv2.contourArea(leader.corners)
        enclosing=[]
        for p in evaluated[:80]:
            area=cv2.contourArea(p.corners)
            if (area < leader_area*1.16 or area > leader_area*2.15
                or p.score < leader.score-.44 or p.evidence < .46):
                continue
            if all(cv2.pointPolygonTest(p.corners,tuple(map(float,xy)),False)>=-0.1
                   for xy in leader.corners):
                enclosing.append(p)
        if enclosing:
            enclosing.sort(key=lambda p:cv2.contourArea(p.corners),reverse=True)
            chosen=enclosing[0]
            evaluated=[chosen]+[p for p in evaluated if p is not chosen]
    # The same print can yield several candidates a few pixels apart.
    result=[]
    for p in evaluated:
        if any(np.mean(np.linalg.norm(p.corners-c.corners,axis=1))<min(h,w)*.028 for c in result):
            continue
        result.append(p)
        if len(result)>=maximum:break
    return result


def photo_quad_candidates(image, max_side=1050, maximum=5):
    """Return ranked image-space proposals with conservative reliability flags.

    Can return an empty list: no document was reliably segmented.
    """
    h,w=image.shape[:2]
    if min(h,w)<50:return []
    # Shrink before converting depth or channels, even for direct core API calls.
    scale=min(1.,1900/max(h,w))
    if scale<1:
        image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    if image.dtype==np.uint16:
        image=cv2.convertScaleAbs(image,alpha=1/257)
    scan_gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image
    from scan_boundary import scan_photo_quads, _refine
    from scan_layout import prints, separate_small_prints
    scan_quads=scan_photo_quads(scan_gray)
    extra=prints(scan_gray,image if image.ndim==3 else None)
    if len(extra)>len(scan_quads) and len(extra)>=2:
        scan_quads=[_refine(scan_gray,q) for q in extra]
        separate_small_prints(scan_quads)
        scan_quads.sort(key=lambda q:(round(float(q[:,1].mean())/(scan_gray.shape[0]*.06)),
                                     float(q[:,0].mean())))
    if scan_quads:
        factor = np.float32([w/scan_gray.shape[1], h/scan_gray.shape[0]])
        return [QuadProposal(np.ascontiguousarray(q*factor), 3., .85, 'Фото на скане')
                for q in scan_quads[:maximum]]
    gray=scan_gray
    scale=min(1.,max_side/max(h,w))
    if scale<1:
        gray=cv2.resize(gray,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_AREA)
    candidates=[]
    _contours(gray,candidates)
    _line_quads(gray,candidates)
    results=_rank(gray,candidates,maximum)
    for r in results:r.corners=np.ascontiguousarray(r.corners/scale,dtype=np.float32)
    # Background segmentation beats line geometry when prints are almost
    # axis-aligned and one or two sides are genuinely outside the camera FOV.
    # It is a separate proposal, not a destructive replacement of other modes.
    from paper_boundary import paper_background_quad
    paper = paper_background_quad(image, max_side=max_side)
    if paper is not None:
        factor=np.float32([w/scan_gray.shape[1],h/scan_gray.shape[0]])
        p = QuadProposal(np.ascontiguousarray(paper.corners*factor, np.float32),
                         score=2.2+paper.confidence, evidence=paper.confidence, curves=paper.curves*factor if paper.curves is not None else None,
                         origin='Бумага/фон (часть краёв за кадром)')
        results = [p] + [r for r in results if np.mean(np.linalg.norm(
            p.corners-r.corners,axis=1))>min(h,w)*.017]
    if results:
        best=results[0]
        q=best.corners/np.float32([w,h])
        margin=np.minimum(q,1-q)
        # At the edge of the frame, a strong interior diagonal can easily
        # outrank the missing side. Only crop on coherent exterior evidence.
        clipped=(margin.min(axis=1)<.015).any()
        safe=True
        if best.origin.startswith('Бумага'):
            visible=[]
            for a,b in zip(q,np.roll(q,-1,axis=0)):
                midpoint=(a+b)*.5
                if np.minimum(midpoint,1-midpoint).min()<.015:continue
                v=b-a
                n=np.float32([-v[1],v[0]])/np.linalg.norm(v)
                t=np.linspace(.06,.94,100)[:,None]
                xy=(a+t*v)
                def sample(dist):
                    p=(xy+n*dist)*np.float32(gray.shape[::-1])
                    return _sample_field(gray,p[:,0],p[:,1])
                outside=sample(-.013)
                visible.append(np.mean(abs(sample(.013)-outside)>14)>.55 and np.std(outside)<32
                               and np.mean(outside)>170)
            safe=bool(visible and all(visible))
        elif clipped:
            safe=best.score>2.95 and best.evidence>.65
        elif best.origin=='Прямые края':
            safe=best.evidence>.55 and best.score>2.45
        if not safe:
            frame=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
            results.insert(0,QuadProposal(frame,0.,0.,'Весь кадр'))
    # A complete perspective view can sit on a patterned page. In that case
    # the outer page often wins a threshold-based foreground segmentation.
    from camera_edges import photographed_print
    # Preserve the original paper boundary when the detector has already
    # identified a complete print. The inset is only useful on ambiguous backgrounds.
    ambiguous = not results or results[0].origin in ('Весь кадр','Прямые края') or (
        results[0].origin.startswith('Бумага') and results[0].curves is None)
    camera = photographed_print(scan_gray) if ambiguous else None
    if camera is not None:
        inner,outer,confidence = camera
        factor = np.float32([w/scan_gray.shape[1],h/scan_gray.shape[0]])
        if (results and results[0].origin=='Прямые края' and
                np.mean(np.linalg.norm(results[0].corners-outer*factor,axis=1))<min(h,w)*.025):
            return results[:maximum]
        proposed = [QuadProposal(q*factor,2.5+confidence,confidence,label)
                    for q,label in ((inner,'Телефон · без фона'),(outer,'Телефон · край бумаги'))]
        results = proposed + [r for r in results if r.curves is not None or
            np.mean(np.linalg.norm(r.corners-outer*factor,axis=1))>min(h,w)*.012]
    return results[:maximum]


def detect_photo_quad_improved(image):
    h,w=image.shape[:2]
    fallback=np.float32([[2,2],[w-3,2],[w-3,h-3],[2,h-3]])
    results=photo_quad_candidates(image)
    if not results:
        return fallback,False,'Контур ненадёжен. Укажи четыре угла вручную.'
    best=results[0]
    if best.origin=="Весь кадр":
        return best.corners,False,"Нет уверенного контура. Оставлен весь кадр."
    if best.evidence<.21 or best.score<1.18:
        return best.corners,False,'Контур предложен с низкой уверенностью. Проверь четыре угла.'
    return best.corners,True,('Предложен контур («'+best.origin+'»). '
                              'Проверь углы, при необходимости переключи вариант.')
