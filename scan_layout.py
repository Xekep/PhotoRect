"""Search for separated rectangular prints across a range of paper tones."""
import cv2
import numpy as np
from scan_boundary import _ordered_box


def _support(gray, q):
    h,w=gray.shape
    t=np.linspace(.055,.945,80,dtype=np.float32)
    edges=np.roll(q,-1,axis=0)-q
    normals=edges[:,::-1]*np.float32([-1,1])/np.linalg.norm(edges,axis=1)[:,None]
    pts=q[:,None,:]+t[None,:,None]*edges[:,None,:]
    def sample(dist):
        xy=pts+dist*normals[:,None,:]
        return cv2.remap(gray,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=250)
    outside=np.maximum(sample(-5),sample(-11))
    inside=np.minimum(sample(6),sample(13))
    quality=((outside>=218)&(outside.astype(float)-inside>9)).mean(axis=1)
    white=(outside>=215).mean(axis=1)
    return white,quality


def _proposals(gray, rgb):
    h,w=gray.shape
    unit=max(2,round(min(h,w)*.004))
    layers=[(gray,level) for level in (226,208,185,155)]
    low=gray
    if rgb is not None:
        low=cv2.min(rgb[:,:,0],cv2.min(rgb[:,:,1],rgb[:,:,2]))
        layers.extend((low,level) for level in (220,201,178))
    barriers=np.zeros_like(gray)
    small=cv2.resize(gray,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    edges=cv2.Canny(cv2.GaussianBlur(small,(3,3),0),12,42)
    lines=cv2.HoughLinesP(edges,1,np.pi/720,threshold=round(.06*min(h,w)),
                          minLineLength=.085*min(h,w),maxLineGap=unit*2)
    if lines is not None:lines=lines*2
    for x,y,u,v in ([] if lines is None else lines[:,0]):
        vec=np.float32([u-x,v-y])
        length=np.linalg.norm(vec)
        if length<min(w,h)*.115 or np.abs(vec).min()>.20*length:continue
        extra=vec/length*unit*6
        cv2.line(barriers,tuple(np.int32([x,y]-extra)),tuple(np.int32([u,v]+extra)),255,unit)
    # Trace individual, weaker straight edges as well as interrupted Hough lines.
    local=np.zeros_like(gray)
    lines=cv2.createLineSegmentDetector().detect(cv2.GaussianBlur(gray,(5,5),0))[0]
    for x,y,u,v in ([] if lines is None else lines[:,0]):
        vec=np.float32([u-x,v-y])
        length=np.linalg.norm(vec)
        if length<min(w,h)*.115 or np.abs(vec).min()>.20*length:continue
        extra=vec/length*unit*4
        cv2.line(local,tuple(np.int32([x,y]-extra)),tuple(np.int32([u,v]+extra)),255,unit)
    if rgb is not None:
        high=cv2.max(rgb[:,:,0],cv2.max(rgb[:,:,1],rgb[:,:,2]))
        layers.append((255-(high-low),237))
    layers=[(c,level,None) for c,level in layers]
    for barrier in (local,barriers,cv2.bitwise_or(local,barriers)):
        layers.extend([(gray,226,barrier),(gray,208,barrier),(low,220,barrier),(low,201,barrier)])
    # The back of a white print may be brighter than the scanner bed.
    if (gray>235).mean()>.35:
        light=cv2.GaussianBlur(low,(9,9),0)
        for level in (237,241,244):
            mask=cv2.threshold(light,level,255,cv2.THRESH_BINARY)[1]
            mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((4*unit+1,)*2,np.uint8))
            mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((6*unit+1,)*2,np.uint8))
            for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                area=cv2.contourArea(c)
                if not .15*w*h<area<.55*w*h:continue
                q=_ordered_box(c)
                x,y,bw,bh=cv2.boundingRect(c)
                touches=sum((x<2,y<2,x+bw>=w-1,y+bh>=h-1))
                if touches<3 and area>.91*cv2.contourArea(q):
                    yield 1.25,q
    seen=set()
    for channel,level,barrier in layers:
        mask=cv2.threshold(channel,level,255,cv2.THRESH_BINARY_INV)[1]
        if barrier is not None:
            mask[barrier>0]=0
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2*unit+1,)*2,np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((unit|1,)*2,np.uint8))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area=cv2.contourArea(c)
            if area < .012*w*h:continue
            q=_ordered_box(c)
            box=cv2.contourArea(q)
            if not .018*w*h<box<.67*w*h or area<.68*box:continue
            lengths=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
            if lengths.min()<.10*min(w,h) or lengths.max()>2.65*lengths.min():continue
            key=tuple(np.rint(q.flatten()/4))
            if key in seen:continue
            seen.add(key)
            white,edge=_support(channel,q)
            fill=area/box
            if white.mean()<.46 or (white>.5).sum()<2 or edge.mean()<.20:continue
            if fill<.72 and white.mean()<.82:continue
            score=fill+.6*white.mean()+.45*edge.mean()
            yield score,q


def _split_touching(image,q):
    """Look for a colour discontinuity across the short axis of a long group."""
    w,h=np.linalg.norm(q[1:3]-q[:2],axis=1)
    if max(w,h)<1.77*min(w,h):
        return [q]
    box=q if h>=w else np.roll(q,1,axis=0)
    height=max(w,h)
    t=np.linspace(.07,.93,100,dtype=np.float32)
    start=box[0]+t[:,None]*(box[1]-box[0])
    direction=(box[3]-box[0])/height
    ys=np.arange(round(height*.29),round(height*.71),dtype=np.float32)
    xy=start+ys[:,None,None]*direction
    def sample(offset):
        return cv2.remap(image,xy+direction*offset,None,cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
    delta=cv2.absdiff(sample(4),sample(-4))
    if delta.ndim==3:delta=delta.max(axis=2)
    # Require a high-contrast change across the print, not a few texture edges.
    strength=np.minimum(delta,55).mean(axis=1)
    peak=strength.argmax()
    if strength[peak]<30 or np.percentile(delta[peak],25)<17:
        return [q]
    cut=direction*ys[peak]
    a,b=box[0]+cut,box[1]+cut
    parts=[np.float32([box[0],box[1],b,a]),np.float32([a,b,box[2],box[3]])]
    return parts if h>=w else [np.roll(p,-1,axis=0) for p in parts]


def prints(gray,rgb=None):
    if (gray>=225).mean()<.038:return []
    found=[]
    ranked=sorted(_proposals(gray,rgb),key=lambda p:-p[0])
    for score,q in ranked:
        # Exclude a bridged group when two disjoint, well supported prints explain it.
        area=cv2.contourArea(q)
        contained=[p for other,p in ranked if other>=score-.36
                   and .24*area<cv2.contourArea(p)<.72*area
                   and cv2.intersectConvexConvex(q,p)[0]>.86*cv2.contourArea(p)]
        if any(cv2.intersectConvexConvex(p,r)[0]<.04*area
               and cv2.contourArea(p)+cv2.contourArea(r)>.74*area
               for j,p in enumerate(contained) for r in contained[:j]):
            continue
        if any(cv2.intersectConvexConvex(q,p)[0]>.15*min(cv2.contourArea(q),cv2.contourArea(p)) for p in found):
            continue
        found.append(q)
    image=gray if rgb is None else rgb
    parts=[]
    for q in found:
        split=_split_touching(image,q)
        if len(split)>1:
            for part in split:
                _extend_split(gray,part)
        parts.extend(split)
    if len(parts)>=2:
        _remaining(gray,parts,rgb)
    return parts


def _extend_split(gray,q):
    # A T-shaped arrangement can leave the wider half cropped at the split.
    # Continue only over uninterrupted content ending at a bright gutter.
    for i in range(4):
        j=(i+1)%4
        edge=q[j]-q[i]
        length=np.linalg.norm(edge)
        normal=np.float32([edge[1],-edge[0]])/length
        base=q[i]+edge*np.linspace(.08,.92,64,dtype=np.float32)[:,None]
        offsets=np.arange(4,int(length*.65),3,dtype=np.float32)
        if not len(offsets):continue
        samples=cv2.remap(gray,base+offsets[:,None,None]*normal,None,cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT,borderValue=255)
        coverage=(samples<216).mean(axis=1)
        clear=np.flatnonzero(coverage<.10)
        if not len(clear) or clear[0]<=8:continue
        midpoint=base.mean(axis=0)+normal*offsets[clear[0]]
        if (3<midpoint[0]<gray.shape[1]-3 and 3<midpoint[1]<gray.shape[0]-3
                and np.percentile(coverage[:clear[0]],15)>.77):
            q[[i,j]]+=normal*offsets[clear[0]]


def _remaining(gray,parts,rgb):
    # Remove confirmed prints to expose connected regions hidden by a neighbour.
    h,w=gray.shape
    mask=np.zeros_like(gray)
    for q in parts:cv2.fillConvexPoly(mask,np.int32(q),255)
    unit=max(2,round(min(h,w)*.005))
    uncovered=cv2.dilate(mask,np.ones((2*unit+1,)*2,np.uint8))==0
    low=gray if rgb is None else cv2.min(rgb[:,:,0],cv2.min(rgb[:,:,1],rgb[:,:,2]))
    for channel,threshold,radius in ((low,219,10),(gray,235,6),(gray,221,6),(gray,204,6)):
        binary=np.uint8((channel<threshold)&uncovered)*255
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((radius*unit+1,)*2,np.uint8))
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((unit*4,)*2,np.uint8))
        for c in cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            area=cv2.contourArea(c)
            if area<.03*w*h:continue
            q=_ordered_box(c)
            box=cv2.contourArea(q)
            lengths=np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
            if lengths.max()>1.9*lengths.min() or area<.70*box:continue
            if any(cv2.intersectConvexConvex(q,p)[0]>.14*box for p in parts):continue
            x,y,bw,bh=cv2.boundingRect(c)
            if np.mean(gray[y:y+bh,x:x+bw]<200)<.13:continue
            parts.append(q)
