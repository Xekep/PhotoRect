"""Find a complete print photographed obliquely on a larger patterned surface."""
from itertools import product
import cv2
import numpy as np


def _segments(gray):
    # Low thresholds matter when faded paper and the surface have similar tones.
    h,w = gray.shape
    detector = cv2.createLineSegmentDetector(0,.8,.6,1.,30.)
    groups = [[] for _ in range(4)]
    for plane in (gray,cv2.createCLAHE(4,(10,10)).apply(gray)):
        lines = detector.detect(plane)[0]
        if lines is None:
            continue
        for pair in lines.reshape(-1,2,2):
            delta = pair[1]-pair[0]
            d = int(abs(delta[1])>abs(delta[0]))
            span,depth = (w,h) if d==0 else (h,w)
            if abs(delta[d])<.155*span:
                continue
            slope = delta[1-d]/delta[d]
            if abs(slope)>.44:
                continue
            c = pair[0,1-d]-pair[0,d]*slope
            center = (c+.5*span*slope)/depth
            if not (.01<center<.33 or .67<center<.99):
                continue
            group = (3 if center<.5 else 1) if d else (0 if center<.5 else 2)
            groups[group].append((abs(delta[d]),slope,c,pair[:,d].copy()))
    return groups


def _profiles(gray,group,d):
    # Sample perpendicular to each line. A weak continuous brightness step counts
    # more than a few very strong transitions inside the image.
    if d:
        gray = gray.T
    depth,span = gray.shape
    profiles = []
    x = np.arange(span,dtype=np.float32)
    for length,m,c,ends in sorted(group,key=lambda item:-item[0]):
        y = x*m+c
        if any(np.max(abs(y-p[0]))<3 for p in profiles):
            continue
        offsets = np.arange(-7,8,dtype=np.float32)[:,None]
        stripe = cv2.remap(gray,np.broadcast_to(x,(15,span)),y+offsets,
                           cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        gap = np.abs(stripe[5:]-stripe[:-5])
        strength = (gap[2:-2].max(axis=0)+np.abs(stripe[10]-stripe[4]))*.5
        support = np.minimum(strength/9,1.)
        support[(y<2)|(y>depth-3)] = 0
        line = np.array([1.,-m,c] if d else [-m,1.,c])
        profiles.append((y,line,support,ends))
        if len(profiles)>=8:
            break
    return profiles


def _join(lines):
    points = []
    for i,line in enumerate(lines):
        a,b = lines[i-1][1],line[1]
        det = a[0]*b[1]-a[1]*b[0]
        points.append(((a[2]*b[1]-a[1]*b[2])/det,(a[0]*b[2]-a[2]*b[0])/det))
    return np.float32(points)


def camera_candidates(gray):
    h0,w0 = gray.shape
    scale = min(1.,800/max(gray.shape))
    if min(gray.shape)*scale<220:
        return []
    if scale<1:
        gray = cv2.resize(gray,(round(w0*scale),round(h0*scale)),interpolation=cv2.INTER_AREA)
    h,w = gray.shape
    groups = _segments(gray)
    if any(not g for g in groups):
        return []
    profiles = [_profiles(gray,g,i%2) for i,g in enumerate(groups)]
    results = []
    for lines in product(*profiles):
        q = _join(lines)
        if np.any(q<1) or np.any(q>[w-2,h-2]) or not cv2.isContourConvex(q):
            continue
        area = cv2.contourArea(q)/(w*h)
        if not .32<area<.955:
            continue
        spans = np.linalg.norm(q-np.roll(q,1,axis=0),axis=1)
        if np.max(spans/np.roll(spans,2))>1.55:
            continue
        evidence,ends,overrun = [],[],[]
        for i,(_,_,support,segment) in enumerate(lines):
            a,b = sorted((q[i,i%2],q[(i+1)%4,i%2]))
            part = support[round(a):round(b)]
            if len(part)<60:
                break
            evidence.append(float(part.mean()))
            # Prefer corners where a physical side really terminates. This
            # separates the print from long unrelated edges of a book or mat.
            x,y = min(segment),max(segment)
            ends.extend((np.exp(-abs(a-x)/9),np.exp(-abs(b-y)/9)))
            overrun.append(min(1.,(max(0,a-x)+max(0,y-b))/35))
        if len(evidence)!=4 or min(evidence)<.43:
            continue
        score = np.mean(evidence)+.22*min(evidence)+.45*np.mean(ends)-.3*np.mean(overrun)+.1*area
        results.append((float(score),float(np.mean(evidence)),q*np.float32([w0/w,h0/h])))
    return sorted(results,key=lambda item:-item[0])


def photographed_print(gray):
    """Require four supported sides and perspective convergence, unlike flatbed scans."""
    results = camera_candidates(gray)
    if not results:
        return None
    score,confidence,q = results[0]
    edges = np.roll(q,-1,axis=0)-q
    unit = edges/np.linalg.norm(edges,axis=1)[:,None]
    if score<1.32 or confidence<.86 or np.max(np.linalg.norm(unit[:2]+unit[2:],axis=1))<.055:
        return None
    # Inset in the print plane so the crop preserves its perspective and
    # aspect. Retain the outer proposal for inscriptions close to the edge.
    square = np.float32([[0,0],[1,0],[1,1],[0,1]])
    matrix = cv2.getPerspectiveTransform(square,q)
    inner = cv2.perspectiveTransform((square*.982+.009)[None],matrix)[0]
    return inner,q,confidence
