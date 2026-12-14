"""Rectangular deskew for prints clipped by the edges of a flatbed scan."""
import math
import numpy as np


def _inscribe(axis, limits, size):
    """Maximize the area of an upright crop inside a rotated scan.

    For any two x coordinates the top and bottom limits need only be checked
    at their endpoints because all four scan half-planes are convex.
    """
    xmin,ymin,xmax,ymax = limits
    if xmax-xmin<15 or ymax-ymin<15:
        raise ValueError('Между выбранными сторонами слишком мало места.')

    def interval(x):
        top = np.full_like(x,ymin)
        bottom = np.full_like(x,ymax)
        for (a,b),end in zip(axis.T,size):
            if abs(b)<1e-10:
                invalid = (a*x < -1e-6) | (a*x > end+1e-6)
                bottom[invalid] = -np.inf
                continue
            edge1,edge2 = -a*x/b,(end-a*x)/b
            top = np.maximum(top,np.minimum(edge1,edge2))
            bottom = np.minimum(bottom,np.maximum(edge1,edge2))
        return top,bottom

    left,right = xmin,xmax
    step = xmax-xmin
    best = 0
    for _ in range(5):
        starts = np.linspace(max(xmin,left-step),min(xmax,left+step),161)
        ends = np.linspace(max(xmin,right-step),min(xmax,right+step),161)
        y0,y1 = interval(starts[:,None])
        y2,y3 = interval(ends[None,:])
        upper = np.maximum(y0,y2)
        lower = np.minimum(y1,y3)
        area = np.maximum(0,ends[None,:]-starts[:,None])*np.maximum(0,lower-upper)
        i,j = np.unravel_index(area.argmax(),area.shape)
        if area[i,j]>best:
            best = area[i,j]
            left,right = starts[i],ends[j]
            top,bottom = upper[i,j],lower[i,j]
        step *= .04
    if not best or min(right-left,bottom-top)<15:
        raise ValueError('Невозможно вписать рамку. Уточните отрезки.')
    return np.array([[left,top],[right,top],[right,bottom],[left,bottom]]) @ axis


def fit_two_sides(segments, shape, print_bounds=None):
    """Infer side identities from two unordered pairs, in native pixel coordinates."""
    pairs = np.asarray(segments,np.float64).reshape(2,2,2)
    h,w = shape[:2]
    if not np.isfinite(pairs).all():
        raise ValueError('Некорректные точки.')
    vectors = pairs[:,1]-pairs[:,0]
    lengths = np.linalg.norm(vectors,axis=1)
    if lengths.min()<10:
        raise ValueError('Выберите точки дальше друг от друга.')
    angles = np.arctan2(vectors[:,1],vectors[:,0])
    # Folding by quarter-turns aligns both parallel and perpendicular sides.
    error = (angles[1]-angles[0]+np.pi/4)%(np.pi/2)-np.pi/4
    if abs(error)>math.radians(9):
        raise ValueError('Нужны параллельные или перпендикулярные стороны. Уточните точки.')
    angle = np.angle(np.sum(lengths**2*np.exp(4j*angles)))/4
    axis = np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
    frame = np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    projected = frame @ axis.T
    low,high = projected.min(axis=0),projected.max(axis=0)
    if print_bounds is not None:
        # Unmarked sides of an individual print may be bounded by other photos.
        # Keep those boundaries unless they meet the physical edge of the bed.
        p = np.asarray(print_bounds,np.float64)
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            local = np.array([a,b]) @ axis.T
            d = np.argmin(np.abs(local[1]-local[0]))
            center = local[:,d].mean()
            if np.min(np.minimum([a,b],np.array([w-1,h-1])-[a,b])[:,d])<2:
                continue
            if center < (p @ axis.T)[:,d].mean():
                low[d] = max(low[d],center)
            else:
                high[d] = min(high[d],center)
    local = pairs @ axis.T
    dimensions = np.argmin(np.abs(local[:,1]-local[:,0]),axis=1)
    for i,d in enumerate(dimensions):
        position = local[i,:,d].mean()
        other = local[1-i,:,d].mean()
        if abs(other-position)<5:
            raise ValueError('Отметьте два разных края фотографии.')
        if position<other:
            low[d] = position
        else:
            high[d] = position
    rect = _inscribe(axis,(*low,*high),(w-1,h-1))
    return np.clip(rect,[0,0],[w-1,h-1]).astype(np.float32)

def pair_error(q, i, j):
    """Angular error of a pair of sides, accounting for their order on the frame."""
    edges = np.roll(q,-1,axis=0)-q
    a,b = np.arctan2(edges[:,1],edges[:,0])[[i,j]]
    return abs((math.degrees(float(b-a))-90*(j-i)+180)%360-180)


def suggest_pair(q, shape, tolerance=3.):
    """Ignore lines along the image boundary, which can be clipped sides."""
    h,w = shape[:2]
    margin = max(1.5,min(h,w)*.001)
    choices = []
    for i in range(4):
        a,b = q[i],q[(i+1)%4]
        if np.min(np.minimum((a+b)/2,[w-1,h-1]-(a+b)/2))<=margin:
            continue
        choices.append(i)
    pairs = [(pair_error(q,i,j),i,j) for i in choices for j in choices if j>i]
    if not pairs:
        return None
    error,i,j = min(pairs)
    return (i,j) if error<=tolerance else None


def align_frame(q, locked, shape):
    """Fit a rectangle to the current frame, keeping opposite sides distinct."""
    q = np.asarray(q,np.float64)
    i,j = locked
    if i==j or pair_error(q,i,j)>9:
        raise ValueError('Отклонение больше 9°. Выбери другой край или укажи стороны по точкам.')
    edges = np.roll(q,-1,axis=0)-q
    directions = np.arctan2(edges[:,1],edges[:,0])-np.arange(4)*np.pi/2
    weights = np.sum(edges**2,axis=1)
    angle = np.angle(np.sum((weights*np.exp(1j*directions))[[i,j]]))
    axis = np.array([[math.cos(angle),math.sin(angle)],[-math.sin(angle),math.cos(angle)]])
    midpoints = (q+np.roll(q,-1,axis=0))*.5 @ axis.T
    limits = midpoints[3,0],midpoints[0,1],midpoints[1,0],midpoints[2,1]
    h,w = shape[:2]
    return _inscribe(axis,limits,(w-1,h-1)).astype(np.float32)


def corresponding_sides(q, segments):
    """Map the two hand-drawn line segments to edges on the fitted rectangle."""
    mid = (q+np.roll(q,-1,axis=0))*.5
    edge = np.roll(q,-1,axis=0)-q
    normals = np.column_stack((-edge[:,1],edge[:,0]))/np.linalg.norm(edge,axis=1)[:,None]
    result = []
    for a,b in np.asarray(segments).reshape(2,2,2):
        distances = np.abs(np.sum(normals*((a+b)*.5-mid),axis=1))
        distances[np.abs(normals@(b-a))>.4*np.linalg.norm(b-a)] = np.inf
        result.append(int(np.argmin(distances)))
    if result[0]==result[1]:
        raise ValueError('Выбери две разные стороны.')
    return tuple(result)


def resize_side(rect, index, delta, shape, *, min_length=16., locked=()):
    """Move one side, preserving the reference lines and staying inside the scan."""
    base = np.array(rect,np.float64,copy=True)
    ids = [index,(index+1)%4]
    a,b = base[ids]
    length = np.linalg.norm(b-a)
    normal = np.array([a[1]-b[1],b[0]-a[0]])/length
    depth = (base[(index+2)%4]-a)@normal
    amount = min(float(np.dot(delta,normal)),max(0.,depth-min_length))
    move = normal*amount
    limits = np.array(shape[1::-1])-1

    # On a tilted scan, a corner can contact a side wall long before the
    # dragged edge reaches its own limit. Let that corner slide along the wall
    # by shortening the other free side's distance to its opposite reference.
    # Only compensate lateral motion: never sacrifice a large part of the
    # frame for a tiny drag into the end of the scan.
    slide = None
    slack = np.zeros((2,2))
    if amount<0 and len(locked)==2 and index not in locked:
        for endpoint,side in enumerate(((index-1)%4,(index+1)%4)):
            if side in locked:continue
            tangent = (b-a)/length if endpoint==0 else (a-b)/length
            axis = int(np.argmax(abs(tangent)))
            if tangent[axis]*move[axis]<0:
                slack[endpoint,axis] = abs(tangent[axis])*max(0.,length-min_length)
                slide = (ids[endpoint],side,axis,tangent)

    fraction = 1.
    for d,limit in enumerate(limits):
        if abs(move[d])>1e-10:
            space = limit-base[ids,d] if move[d]>0 else base[ids,d]
            fraction = min(fraction,max(0.,min(space+slack[:,d])/abs(move[d])))
    base[ids] += move*fraction
    if slide is not None:
        corner,side,axis,tangent = slide
        position = base[corner,axis]
        shift = (np.clip(position,0.,limits[axis])-position)/tangent[axis]
        base[[side,(side+1)%4]] += tangent*shift
    return np.clip(base,0.,limits).astype(np.float32)
