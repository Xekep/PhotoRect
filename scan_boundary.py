from __future__ import annotations
import cv2
import numpy as np


def _ordered_box(contour):
    q = cv2.boxPoints(cv2.minAreaRect(contour))
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    if q[1, 0] < q[3, 0]:
        q = q[[0, 3, 2, 1]]
    return q


def _split_axis(gray):
    """Find long transitions crossing the entire width of a print group."""
    h, w = gray.shape
    if min(h, w) < 50:
        return [(0, h-1)]
    strip = gray[:, round(w*.06):round(w*.94)].astype(np.float32)
    smooth = cv2.GaussianBlur(strip, (3, 3), 0)
    span = max(2, round(min(h, w)*.004))
    delta = np.abs(smooth[2*span:] - smooth[:-2*span])
    strength = np.pad(np.percentile(delta, 25, axis=1), (span, span))
    margin = max(round(h*.12), round(w*.24))
    if margin*2 >= h:
        return [(0, h-1)]
    strength[:margin] = strength[h-margin:] = 0
    white = (strip > 222).mean(axis=1)
    cuts = []
    while strength.max() >= 27:
        peak = int(np.argmax(strength))
        radius = max(12, round(h*.055))
        lo, hi = max(margin, peak-radius), min(h-margin, peak+radius)
        # Bright paper gaps have two physical borders; touching prints have one.
        bright = np.flatnonzero(white[lo:hi] >= .75) + lo
        if len(bright) and np.min(np.abs(bright-peak)) < radius*.65:
            center = int(bright[np.argmin(np.abs(bright-peak))])
            left = right = center
            while left > lo and white[left-1] >= .65:
                left -= 1
            while right+1 < hi and white[right+1] >= .65:
                right += 1
            cuts.append((left, right))
        else:
            cuts.append((peak, peak))
        strength[lo:hi] = 0
    cuts.sort()
    intervals = []
    start = 0
    for left, right in cuts:
        if left-start < margin or h-right < margin:
            continue
        intervals.append((start, left))
        start = right
    intervals.append((start, h-1))
    return intervals


def _split_group(gray, q):
    width = max(2, round(np.linalg.norm(q[1]-q[0])))
    height = max(2, round(np.linalg.norm(q[3]-q[0])))
    target = np.float32([[0, 0], [width-1, 0], [width-1, height-1], [0, height-1]])
    transform = cv2.getPerspectiveTransform(q, target)
    warp = cv2.warpPerspective(gray, transform, (width, height))
    rows, cols = _split_axis(warp), _split_axis(warp.T)
    inverse = np.linalg.inv(transform)
    return [cv2.perspectiveTransform(np.float32([[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]]), inverse)[0]
            for y0,y1 in rows for x0,x1 in cols]


def _refine(gray, q):
    """Fit each print edge to the strongest coherent local transition."""
    h,w = gray.shape
    radius = max(5, round(min(np.linalg.norm(q-np.roll(q,1,axis=0),axis=1))*.035))
    lines = []
    for a,b in zip(q, np.roll(q,-1,axis=0)):
        v = b-a
        normal = np.array([-v[1],v[0]])/np.linalg.norm(v)
        t = np.linspace(.05,.95,100,dtype=np.float32)
        base = a + t[:,None]*v
        offsets = np.arange(-radius,radius+1,dtype=np.float32)
        points = base[:,None,:] + offsets[None,:,None]*normal
        values = cv2.remap(gray,points[:,:,0].astype(np.float32),points[:,:,1].astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        contrast = values[:,:-2]-values[:,2:]
        weighted = contrast - 1.2*np.abs(offsets[1:-1])[None,:]
        best = np.argmax(weighted,axis=1)
        weights = contrast[np.arange(len(best)),best]
        samples = points[np.arange(len(best)),best+1]
        good = weights >= 16
        if np.count_nonzero(good) >= 35:
            # Fit to the coherent set, rejecting isolated texture edges.
            positions = offsets[best+1]
            slopes = np.linspace(-.025,.025,31)*np.linalg.norm(v)
            centers = np.arange(-radius,radius+1)
            residual = positions[None,None,:]-centers[None,:,None]-slopes[:,None,None]*(t[None,None,:]-.5)
            votes = np.sum((np.abs(residual)<=2.2)*np.clip(weights,0,70)[None,None,:]*good,axis=2)
            j,k = np.unravel_index(np.argmax(votes),votes.shape)
            consistent = good & (np.abs(residual[j,k])<=2.2)
            if np.count_nonzero(consistent) >= 35:
                vx,vy,x,y = cv2.fitLine(samples[consistent],cv2.DIST_L2,0,.01,.01).ravel()
                fitted = np.array([-vy,vx],np.float32)
                if abs(np.dot(fitted,normal)) > .999:
                    lines.append(np.r_[fitted,-np.dot(fitted,[x,y])])
                    continue
        lines.append(np.r_[normal,-np.dot(normal,a)])
    corners = []
    for a,b in zip(np.roll(lines,1,axis=0),lines):
        corners.append(np.linalg.solve(np.array([a[:2],b[:2]]),-np.array([a[2],b[2]])))
    return np.clip(np.float32(corners),[0,0],[w-1,h-1]).astype(np.float32)


def _has_light_exterior(gray, q):
    h, w = gray.shape
    supported = 0
    for a,b in zip(q, np.roll(q,-1,axis=0)):
        v = b-a
        length = np.linalg.norm(v)
        if length < 1:
            return False
        normal = np.array([-v[1],v[0]])/length
        t = np.linspace(.08,.92,100)
        points = a + t[:,None]*v - normal*max(3, min(h,w)*.005)
        x,y = np.rint(points).astype(int).T
        valid = (x>=0)&(x<w)&(y>=0)&(y<h)
        if valid.sum() >= 60 and np.mean(gray[y[valid],x[valid]] >= 225) >= .60:
            supported += 1
    return supported >= 2


def _weak_transition(gray, points, normal):
    """Measure even a light shadow on an otherwise white scanner bed."""
    def sample(offset):
        p = points + normal*offset
        return cv2.remap(gray, p[...,0].astype(np.float32), p[...,1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    return np.maximum(0, sample(-3)-sample(0))


def _weak_outline(gray, q):
    """Search outward from the image content for long, faint paper edges."""
    side = min(np.linalg.norm(q-np.roll(q,1,axis=0), axis=1))
    radius = round(side*.22)
    lines, strengths, positions = [], [], []
    for a,b in zip(q, np.roll(q,-1,axis=0)):
        v = b-a
        length = np.linalg.norm(v)
        normal = np.array([-v[1],v[0]])/length
        t = np.linspace(.06,.94,120,dtype=np.float32)
        base = a + t[:,None]*v
        offsets = np.arange(-radius-15, radius+16, dtype=np.float32)
        points = base[:,None,:] + offsets[None,:,None]*normal
        scores = np.clip(_weak_transition(gray, points, normal)/10, 0, 1)
        # Evaluate straight lines with small variations in offset and angle.
        centers = np.arange(-radius,4)
        slopes = np.linspace(-.055,.055,45)*length
        index = np.rint(centers[None,:,None] + slopes[:,None,None]*(t[None,None,:]-.5)
                         - offsets[0]).astype(int)
        index = index.clip(0,len(offsets)-1)
        votes = scores[np.arange(len(t)),index].mean(axis=2)
        j,k = np.unravel_index(np.argmax(votes), votes.shape)
        viable = np.argwhere(votes >= max(.40, votes[j,k]-.08))
        if len(viable):
            # Prefer the outer coherent edge and center the line on its shadow.
            first = viable[:,1].min()
            region = votes[:,first:first+5]
            j,k = np.unravel_index(np.argmax(region), region.shape)
            k += first
        offset, slope = centers[k], slopes[j]
        start = a + normal*(offset-slope/2)
        end = b + normal*(offset+slope/2)
        direction = (end-start)/np.linalg.norm(end-start)
        n = np.array([-direction[1],direction[0]])
        lines.append(np.r_[n,-np.dot(n,start)])
        strengths.append(votes[j,k])
        positions.append(offset)
    # Require separate, coherent paper edges before accepting a faint outline.
    if min(strengths)<.5 or sum(o < -side*.012 for o in positions)<2:
        return None
    corners = []
    for a,b in zip(np.roll(lines,1,axis=0),lines):
        corners.append(np.linalg.solve(np.array([a[:2],b[:2]]), -np.array([a[2],b[2]])))
    found = np.float32(corners)
    result = found.copy()
    # A white margin may hide the fourth edge. Continue the two adjacent
    # side traces if both extend beyond the printed image and agree in length.
    limit = round(side*.20)
    for i in range(4):
        if positions[i] < -side*.025:
            continue
        a,b = found[(i-1)%4], found[i]
        c,d = found[(i+1)%4], found[(i+2)%4]
        e1 = _trace_extension(gray,a,b,True,limit)
        e2 = _trace_extension(gray,c,d,False,limit)
        if min(e1,e2)<side*.035 or abs(e1-e2)>side*.06:
            continue
        result[i] = b+(b-a)/np.linalg.norm(b-a)*e1
        result[(i+1)%4] = c+(c-d)/np.linalg.norm(c-d)*e2
    return result


def _trace_extension(gray, a, b, at_end, limit):
    if limit < 9:
        return 0.
    v = b-a
    direction = v/np.linalg.norm(v)
    normal = np.array([-direction[1],direction[0]])
    origin = b if at_end else a
    direction = direction if at_end else -direction
    distance = np.arange(limit+1,dtype=np.float32)
    base = origin + distance[:,None]*direction
    points = base[:,None,:] + np.arange(-4,5)[None,:,None]*normal
    support = _weak_transition(gray,points,normal).max(axis=1) >= 1
    window = max(9,round(limit*.15))
    smooth = np.convolve(support.astype(np.float32), np.ones(window)/window, mode='same')
    candidates = np.flatnonzero((smooth>=.55)&(distance>=window))
    # Isolated dust and JPEG artefacts must not extend the paper boundary.
    for endpoint in candidates[::-1]:
        if np.mean(support[:endpoint+1])>=.48:
            return float(endpoint)
    return 0.


def _valid_scan_quad(gray, quad):
    h,w = gray.shape
    lengths = np.linalg.norm(quad-np.roll(quad,1,axis=0),axis=1)
    return (cv2.isContourConvex(quad) and lengths.min() > .12*min(h,w)
            and lengths.max() < 3*lengths.min()
            and _has_light_exterior(gray,quad))


def scan_photo_quads(gray):
    """Return individual prints on a light scanner bed or album page."""
    h,w = gray.shape
    white_share = np.mean(gray >= 235)
    if min(h,w) < 100 or white_share < .18:
        return []
    mask = np.uint8(gray < 210)*255
    unit = max(1,round(min(h,w)/350))
    mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((2*unit+1,2*unit+1),np.uint8))
    mask = cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((4*unit+1,4*unit+1),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    quads = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < (.025 if white_share > .65 else .045)*h*w:
            continue
        q = _ordered_box(contour)
        box_area = cv2.contourArea(q)
        if area < .80*box_area:
            if white_share > .65 and area > .55*box_area:
                weak = _weak_outline(gray,q)
                if weak is not None:
                    weak = np.clip(weak,[0,0],[w-1,h-1]).astype(np.float32)
                    if _valid_scan_quad(gray,weak):
                        quads.append(weak)
            continue
        for part in _split_group(gray,q):
            if cv2.contourArea(part) < .045*h*w:
                continue
            refined = _refine(gray,part)
            if _valid_scan_quad(gray,refined):
                quads.append(refined)
    if len(quads) < 2:
        return []
    quads.sort(key=lambda q: (round(float(q[:,1].mean())/(h*.06)), float(q[:,0].mean())))
    return quads
