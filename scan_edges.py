"""Find alternate boundaries of one numbered print, independently of the sheet."""
from dataclasses import dataclass
import cv2
import numpy as np

from border_detector import QuadProposal
from two_sides import fit_two_sides
from photo_core import display_rgb, fit_image, is_valid_quad


@dataclass
class EdgeReview:
    image: np.ndarray
    offset: np.ndarray
    scale: np.ndarray
    options: list[QuadProposal]

    def local(self, points):
        return (points-self.offset)*self.scale


def _side_options(gray, a, b, radius, occupied):
    """Vote for lines in a narrow strip. Positive distances point into the print."""
    edge = b-a
    length = np.linalg.norm(edge)
    normal = np.float32([-edge[1],edge[0]])/length
    t = np.linspace(.06,.94,128,dtype=np.float32)
    margin = radius+round(length*.045)+6
    grid = (a+t[:,None]*edge)[:,None,:] + normal*np.arange(-margin,margin+1,dtype=np.float32)[:,None]
    strip = cv2.remap(gray,grid,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    strip = cv2.GaussianBlur(strip,(5,1),.9).astype(np.float32)
    # A consistent transition may be faint or reverse sign on a white margin.
    delta = np.abs(strip[:,4:] - strip[:,:-4])
    signal = .78*np.minimum(delta/34,1.) + .22*delta/255
    # Do not vote for the next print's contour. Both sides of the
    # transition must fall outside the other numbered photos.
    taken = cv2.remap(occupied,grid,None,cv2.INTER_NEAREST)
    signal[(taken[:,4:] | taken[:,:-4])>0] = 0
    rows = np.arange(len(t))
    centers = np.arange(-radius,radius+1)
    slopes = np.linspace(-.075,.075,51,dtype=np.float32)*length
    shifts = np.rint(slopes[:,None]*(t-.5)).astype(np.int32)
    votes = []
    for shift in shifts:
        at = centers[:,None]+shift+margin-2
        score = signal[rows,at]
        votes.append(score.mean(axis=1)*.65+(score>.24).mean(axis=1)*.35)
    votes = np.asarray(votes)
    # Penalise large rotations so the print edge wins over short internal lines.
    votes -= .09*np.abs(slopes[:,None])/max(1,.075*length)
    peaks = []
    for _ in range(7):
        j,k = np.unravel_index(votes.argmax(),votes.shape)
        strength = float(votes[j,k])
        if strength<.29:
            break
        offset = centers[k]
        slope = slopes[j]
        peaks.append((strength,offset,slope))
        votes[:,np.abs(centers-offset)<=max(4,radius*.045)] = -1

    def line(peak):
        _,offset,slope = peak
        v = edge+normal*slope
        n = np.float32([-v[1],v[0]])/np.linalg.norm(v)
        return np.r_[n,np.dot(n,(a+b)*.5+normal*offset)]

    current = line((0,0,0))
    if not peaks:
        return [current]*4,0.
    strong = peaks[0]
    reliable = [p for p in peaks if p[0]>=max(.32,strong[0]*.48)] or [strong]
    nearest = max(peaks,key=lambda p:p[0]-.60*abs(p[1])/radius)
    outer = min(reliable,key=lambda p:p[1])
    inner = max(reliable,key=lambda p:p[1])
    return [line(p) for p in (nearest,strong,outer,inner)],nearest[0]


def _intersections(lines):
    result = []
    for previous,current in zip(np.roll(lines,1,axis=0),lines):
        pair = np.stack((previous,current))
        if abs(np.linalg.det(pair[:,:2]))<.25:
            return None
        result.append(np.linalg.solve(pair[:,:2],pair[:,2]))
    return np.float32(result)


def _overlap(q, other):
    return cv2.intersectConvexConvex(q,other)[0]/max(1.,cv2.contourArea(other))


def review_print(source, work_shape, frames, index):
    """Map a padded native crop back to the same coordinates as the main canvas."""
    h,w = work_shape[:2]
    height,width = source.shape[:2]
    factor = np.float32([(width-1)/(w-1),(height-1)/(h-1)])
    active = frames[index]
    q = active.corners
    full = q*factor
    short = np.linalg.norm(full-np.roll(full,1,axis=0),axis=1).min()
    pad = max(12,short*.17) if len(frames)>1 else max(width,height)
    lo = np.maximum(0,np.floor(full.min(axis=0)-pad)).astype(int)
    hi = np.minimum([width,height],np.ceil(full.max(axis=0)+pad+1)).astype(int)
    patch = source[lo[1]:hi[1],lo[0]:hi[0]]
    if min(patch.shape[:2])<16:
        raise ValueError('Слишком маленькая область поиска.')
    preview = display_rgb(fit_image(patch,1600)[0])
    scale = np.float32((np.array(preview.shape[1::-1])-1)/(hi-lo-1))
    first = QuadProposal(q.copy(),active.score,active.evidence,'Текущая рамка',active.curves)
    review = EdgeReview(preview,lo/factor,factor*scale,[first])
    local = review.local(q).astype(np.float32)
    gray = cv2.cvtColor(preview,cv2.COLOR_RGB2GRAY)
    radius = max(6,round(short*scale.min()*.125))
    if np.min(np.linalg.norm(local-np.roll(local,1,axis=0),axis=1))<10:
        return review
    existing = [f.corners for i,f in enumerate(frames) if i!=index]
    occupied = np.zeros_like(gray)
    for neighbor in existing:
        cv2.fillConvexPoly(occupied,np.int32(review.local(neighbor)),1)
    sides,support = zip(*[_side_options(gray,a,b,radius,occupied)
                           for a,b in zip(local,np.roll(local,-1,axis=0))])
    area = cv2.contourArea(q)
    for label,lines in zip(('Ближние края','Контрастные края','Внешние края','Внутренние края'),
                           zip(*sides)):
        points = _intersections(lines)
        if points is None:
            continue
        candidate = np.clip(points/review.scale+review.offset,[0,0],[w-1,h-1]).astype(np.float32)
        if not is_valid_quad(candidate) or cv2.contourArea(candidate,oriented=True)<=0:
            continue
        if not .62*area <= cv2.contourArea(candidate) <= 1.50*area or _overlap(candidate,q)<.62:
            continue
        if any(_overlap(candidate,n)>_overlap(q,n)+.018 for n in existing):
            continue
        if any(item.curves is None and np.linalg.norm((candidate-item.corners)*review.scale,axis=1).max()<1.5
               for item in review.options):
            continue
        review.options.append(QuadProposal(candidate,active.score,active.evidence,label))

    # Deskew from the best visible pair, without forcing a clipped corner to
    # become one of the four corners of a perspective transform.
    segments = []
    for i in np.argsort(support)[::-1][:2]:
        if support[i]<.38:
            continue
        n1,n2,d = sides[i][0]
        n = np.array([n1,n2])
        ends = local[[i,(i+1)%4]]
        fitted = ends+(d-ends@n)[:,None]*n
        segments.append((fitted/review.scale+review.offset)*factor)
    if len(segments)==2:
        try:
            rect = fit_two_sides(segments,source.shape,full if existing else None)/factor
        except ValueError:
            pass
        else:
            if (is_valid_quad(rect) and _overlap(rect,q)>.6 and
                    all(_overlap(rect,n)<=_overlap(q,n)+.018 for n in existing) and
                    all(np.linalg.norm((rect-o.corners)*review.scale,axis=1).max()>=1.5
                        for o in review.options)):
                review.options.append(QuadProposal(rect,active.score,active.evidence,'По двум сторонам'))
    return review
