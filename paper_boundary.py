"""Conservative paper/background detector for clipped and nearly axis-aligned photos.

This is NOT a trained neural network. Uses brightness, outer-strip texture, and
spatially coherent LAB contrast. Designed to avoid picking scene horizon,
internal frames, hair, or clothing as physical paper edges.
"""
from __future__ import annotations
import cv2
import numpy as np
from dataclasses import dataclass

@dataclass
class PaperProposal:
    corners: np.ndarray
    confidence: float
    diagnostics: dict
    curves: np.ndarray | None = None


def _strip_statistics(gray, axis, side):
    h,w=gray.shape
    n=h if axis==0 else w
    other=w if axis==0 else h
    thickness=max(3,round(n*.018))
    start=round(.16*other)
    stop=round(.84*other)
    if axis==0:
        s=gray[:thickness,start:stop] if side==0 else gray[-thickness:,start:stop]
    else:
        s=gray[start:stop,:thickness] if side==0 else gray[start:stop,-thickness:]
    return float(np.median(s)), float(np.std(s))


def _axis_scores(gray):
    h,w=gray.shape
    inside=gray[round(h*.35):round(h*.65),round(w*.35):round(w*.65)]
    center_median=float(np.median(inside))
    sides=[]
    for axis in (0,1):
        pair=[]
        for side in (0,1):
            med,std=_strip_statistics(gray,axis,side)
            # Printed-photo background is often light, but texture-free exterior
            # is key. Clamp noisy or dark (actual photo) strips out.
            b=max(0.,(med-center_median-12.)/45.)
            hom=max(0.,(32.-std)/24.)
            pair.append(min(3.,b)*hom)
        sides.append(pair)
    # Require coherent evidence that the camera sees paper *and background*.
    return sides


def _smoothed_projection(lab, axis, span):
    h,w=lab.shape[:2]
    smooth=cv2.GaussianBlur(lab,(0,0),4.5)
    if axis==0:
        before=smooth[:-2*span, :, :]
        after=smooth[2*span:, :, :]
    else:
        before=smooth[:, :-2*span, :]
        after=smooth[:, 2*span:, :]
    dist=np.linalg.norm(after-before,axis=2)
    if axis==0:
        # Reject details local to the person rather than a full paper edge.
        region=dist[:,round(w*.12):round(w*.88)]
        signal=np.percentile(region,35,axis=1)
    else:
        region=dist[round(h*.12):round(h*.88),:]
        signal=np.percentile(region,35,axis=0)
    signal=np.pad(signal,(span,span),mode='edge')
    return cv2.GaussianBlur(signal.reshape(-1,1).astype('float32'),(1,0),sigmaX=0,sigmaY=4).ravel()


def _detect_end(signal, which, n):
    # Crop may hide one or more sides: do not claim corners outside the frame.
    start=max(6,round(n*.023))
    end=round(n*.45)
    if which==0:
        indices=np.arange(start,end)
    else:
        indices=np.arange(n-end,n-start)
    values=signal[indices]
    if values.size<8:
        return None,0.
    peak=float(np.max(values))
    # Require a long, coherent image-wide transition; a garment edge does
    # not have enough support in the robust low-quantile projection.
    if peak < 10.:
        return None,0.
    cutoff=max(10., peak*.21)
    maxima=[]
    for j in range(2,len(indices)-2):
        if (values[j]>=cutoff and values[j]>=values[j-1] and
            values[j]>=values[j+1] and values[j]>=values[j-2] and values[j]>=values[j+2]):
            maxima.append((int(indices[j]),float(values[j])))
    if not maxima:
        return None,0.
    # The outermost plausible transition is the physical paper edge, not its
    # black image window, photographer's logo, or internal printed border.
    maxima.sort(key=lambda a:a[0],reverse=which==1)
    pos,mag=maxima[0]
    if which==1:
        # Thick paper throws a second straight edge (cast shadow) just outside
        # its real border. In this short cluster prefer the stronger physical
        # edge rather than the outermost shadow edge.
        cluster=[peak for peak in maxima if abs(peak[0]-pos)<round(n*.044)]
        pos,mag=max(cluster,key=lambda pair:pair[1])
    # If the chosen peak is broad, look toward the exterior to preserve
    # the thin paper margin rather than cut it off.
    toward=-1 if which==0 else 1
    step=0
    while (0<=pos+toward<n and step < min(9,round(n*.012)) and
           signal[pos+toward]>.24*mag):
        pos+=toward
        step+=1
    return float(pos), float(mag)


def _fit_clipped_side(lab, side):
    """Fit one nearly full-length paper edge using local color transitions."""
    h,w = lab.shape[:2]
    span = max(3,round(min(h,w)*.008))
    smooth = cv2.GaussianBlur(lab,(5,5),0)
    delta = np.linalg.norm(smooth[:,2*span:]-smooth[:,:-2*span],axis=2)
    delta = np.pad(delta,((0,0),(span,span)),mode='constant')
    ys = np.rint(np.linspace(.015*(h-1),.985*(h-1),140)).astype(int)
    fractions = ys/(h-1)-.5
    margin = max(2*span,round(w*.008))
    search_width = round(w*.24)
    centers = (np.arange(margin,search_width) if side==0 else
               np.arange(w-search_width,w-margin))
    slopes = np.linspace(-.13*w,.13*w,max(13,round(.26*w/2)))
    indices = np.rint(centers[None,:,None]+slopes[:,None,None]*fractions[None,None,:]).astype(np.int32)
    valid = (indices>=span)&(indices<w-span)
    vals = delta[ys,indices.clip(0,w-1)]*valid
    # Require a coherent transition across the frame, including its ends.
    scores = np.minimum(vals,90).mean(axis=2)*np.mean(vals>=30,axis=2)
    j,k = np.unravel_index(np.argmax(scores),scores.shape)
    coarse = centers[k]+slopes[j]*fractions
    support = vals[j,k]
    if np.mean(support>=30)<.50 or np.median(support)<30:
        return None
    # Locate the sharp edge in the neighborhood of the broad LAB transition.
    xx = np.rint(coarse[:,None]+np.arange(-span,span+1)).astype(int).clip(1,w-2)
    narrow = np.linalg.norm(smooth[ys[:,None],xx+1]-smooth[ys[:,None],xx-1],axis=2)
    best = np.argmax(narrow,axis=1)
    samples = xx[np.arange(len(ys)),best]
    good = (support>=18)&(narrow[np.arange(len(ys)),best]>=8)
    if np.count_nonzero(good)<65:
        return None
    vx,vy,x,y = cv2.fitLine(np.float32(np.column_stack([samples[good],ys[good]])),
                            cv2.DIST_WELSCH,0,.01,.01).ravel()
    if abs(vy)<.95:
        return None
    slope = vx/vy
    intercept = x-slope*y
    endpoints = np.array([intercept,intercept+slope*(h-1)])
    inward = 1 if side==0 else -1
    rim_width = max(2,round(w*.012))
    rim = lab[ys,:rim_width] if side==0 else lab[ys,-rim_width:]
    rim_median = np.median(rim.reshape(-1,3),axis=0)
    curve = _trace_clipped_side(smooth,delta,endpoints,rim_median,inward,span)
    if np.any(curve[:,0]<margin) or np.any(curve[:,0]>w-1-margin):
        return None
    edge = np.interp(ys,curve[:,1],curve[:,0])
    path_support = cv2.remap(delta,edge.astype(np.float32).reshape(-1,1),
                             ys.astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR).ravel()
    if min(np.mean(c>=18) for c in np.array_split(path_support,5))<.72 or np.median(path_support)<40:
        return None
    distance = span+2
    outside_x = np.rint(edge-inward*distance).astype(int)
    inside_x = np.rint(edge+inward*distance).astype(int)
    exterior = lab[ys,outside_x.clip(0,w-1)]
    interior = lab[ys,inside_x.clip(0,w-1)]
    outside_median = np.median(exterior,axis=0)
    texture = np.percentile(np.linalg.norm(exterior-outside_median,axis=1),90)
    contrast = np.median(np.linalg.norm(exterior-interior,axis=1))
    if texture>44 or contrast<40 or outside_median[0]<145:
        return None
    if np.linalg.norm(rim_median-outside_median)>24:
        return None
    return curve, outside_median, float(contrast)


def _trace_clipped_side(lab, broad_gradient, endpoints, exterior, inward, span):
    """Follow a bent paper edge with a smooth, color-supported path."""
    h,w = lab.shape[:2]
    t = np.linspace(0,1,65,dtype=np.float32)
    ys = t*(h-1)
    predicted = endpoints[0]*(1-t)+endpoints[1]*t
    radius = max(6,span*2,round(w*.05))
    offsets = np.arange(-radius,radius+1,dtype=np.float32)
    xs = predicted[:,None]+offsets[None,:]
    rows = np.broadcast_to(ys[:,None],xs.shape).astype(np.float32)
    narrow = np.linalg.norm(lab[:,2:]-lab[:,:-2],axis=2)
    narrow = np.pad(narrow,((0,0),(1,1)),mode='constant')
    narrow = cv2.GaussianBlur(narrow,(3,9),0)
    broad = cv2.GaussianBlur(broad_gradient,(3,9),0)
    fine = cv2.remap(narrow,xs,rows,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    wide = cv2.remap(broad,xs,rows,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    outside = cv2.remap(lab,xs-inward*(span+2),rows,cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE)
    background_error = np.linalg.norm(outside-exterior,axis=2)
    score = (.70*np.minimum(fine/35,1)+.30*np.minimum(wide/75,1)
             -.20*np.minimum(background_error/50,1)-.008*np.abs(offsets))
    score[(xs<2)|(xs>w-3)] = -10
    # Penalize discontinuous jumps onto grid lines or details inside the print.
    penalty = .075*(offsets[:,None]-offsets[None,:])**2
    parents = np.zeros(score.shape,np.int32)
    cumulative = score[0]
    for i in range(1,len(t)):
        choices = cumulative[:,None]-penalty
        parents[i] = np.argmax(choices,axis=0)
        cumulative = choices[parents[i],np.arange(len(offsets))]+score[i]
    path = np.empty(len(t),np.int32)
    path[-1] = np.argmax(cumulative)
    for i in range(len(t)-1,0,-1):
        path[i-1] = parents[i,path[i]]
    curve_x = xs[np.arange(len(t)),path]
    curve_x = cv2.GaussianBlur(curve_x.reshape(-1,1),(1,5),0).ravel()
    # A small inward allowance removes the transition pixel itself.
    curve_x += inward*1.8
    return np.column_stack([curve_x,ys]).astype(np.float32)


def _clipped_side_pair(lab):
    """Recover opposite visible edges, including tilted and textured backgrounds."""
    if min(lab.shape[:2])<100:
        return None
    for axis in (1,0):
        work = lab if axis==1 else np.ascontiguousarray(lab.transpose(1,0,2))
        h,w = work.shape[:2]
        rim_width = max(2,round(w*.012))
        left_rim = work[:,:rim_width].reshape(-1,3)
        right_rim = work[:,-rim_width:].reshape(-1,3)
        med1,med2 = np.median(left_rim,axis=0),np.median(right_rim,axis=0)
        # Both exterior strips should depict the same light surface. This
        # rejects scene boundaries, and permits printed grid lines on paper.
        if min(med1[0],med2[0])<145 or np.linalg.norm(med1-med2)>30:
            continue
        texture = max(np.percentile(np.linalg.norm(rim-med,axis=1),90)
                      for rim,med in ((left_rim,med1),(right_rim,med2)))
        if texture>45:
            continue
        left = _fit_clipped_side(work,0)
        if left is None:
            continue
        right = _fit_clipped_side(work,1)
        if right is None:
            continue
        a,b = left[0],right[0]
        if np.min(b[:,0]-a[:,0])<.55*w or np.linalg.norm(left[1]-right[1])>28:
            continue
        top = np.linspace(a[0],b[0],len(a),dtype=np.float32)
        bottom = np.linspace(b[-1],a[-1],len(a),dtype=np.float32)
        curves = np.stack([top,b,bottom,a[::-1]])
        if axis==0:
            curves = curves[[3,2,1,0],::-1,::-1].copy()
        q = curves[:,0].copy()
        return PaperProposal(q,.87,{'mode':'clipped-side-pair',
                                    'axis':'vertical' if axis==1 else 'horizontal',
                                    'edge_support':(left[2],right[2]),'clipped_sides':2},curves)
    return None


def paper_background_quad(image,max_side=1050):
    h0,w0=image.shape[:2]
    scale=min(1.,max_side/max(h0,w0))
    if scale<1:
        im=cv2.resize(image,(round(w0*scale),round(h0*scale)),interpolation=cv2.INTER_AREA)
    else:
        im=image
    if im.ndim==2:
        rgb=cv2.cvtColor(im,cv2.COLOR_GRAY2RGB)
    else:
        rgb=im
    if rgb.dtype==np.uint16:
        rgb=(rgb.astype(np.float32)/257).astype(np.uint8)
    rgb=np.ascontiguousarray(rgb)
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB).astype(np.float32)
    pair = _clipped_side_pair(lab)
    if pair is not None:
        factor = np.float32([(w0-1)/(lab.shape[1]-1),(h0-1)/(lab.shape[0]-1)])
        pair.curves *= factor
        pair.corners = pair.curves[:,0].copy()
        return pair
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    h,w=gray.shape
    strength=_axis_scores(gray)
    sums=[sum(strength[0]),sum(strength[1])]
    axis=int(np.argmax(sums))
    # Need convincing exterior on one side and stronger evidence than on the
    # perpendicular axis. This is intentionally NOT used on arbitrary scenes.
    if max(strength[axis])<.55 or sums[axis]<sums[1-axis]*1.30:
        return None
    n=h if axis==0 else w
    span=max(5,round(min(w,h)*.014))
    projection=_smoothed_projection(lab,axis,span)
    low,v_low=_detect_end(projection,0,n)
    high,v_high=_detect_end(projection,1,n)
    # Never infer an edge solely from dark content; exterior must look like
    # actual external surface. If one end is physically cropped, clip to frame.
    if strength[axis][0]<.55:low=None
    if strength[axis][1]<.55:high=None
    if low is None and high is None:
        return None
    lo=0. if low is None else low
    hi=float(n-1) if high is None else high
    if hi-lo < n*.48:
        return None
    if axis==0:
        q=np.float32([[0,lo],[w-1,lo],[w-1,hi],[0,hi]])
    else:
        q=np.float32([[lo,0],[hi,0],[hi,h-1],[lo,h-1]])
    q/=scale
    # Strength of the image-wide edge is evidence but NOT a guarantee.
    confidence=min(.87,.33+.12*max(strength[axis])+.014*min(20,max(v_low,v_high)))
    return PaperProposal(q,float(confidence),{
        'mode':'paper-vs-background', 'axis': 'horizontal' if axis==0 else 'vertical',
        'outer_strips':strength,'edge_positions':(low,high),
        'edge_support':(v_low,v_high),'clipped_sides':2-int(low is not None)-int(high is not None),
    })
