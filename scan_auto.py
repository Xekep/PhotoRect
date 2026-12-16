"""Initial print geometry and optional face orientation. Never run on saved projects."""
from dataclasses import replace

import cv2
import numpy as np

import ai_pack
from photo_core import display_rgb, fit_image, rectify, is_valid_quad
from two_sides import _inscribe, pair_error


def _edge_support(gray, a, b):
    """Fraction of a proposed edge with a consistent transition across it."""
    v = b-a
    normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    points = a + np.linspace(.06, .94, 80)[:, None]*v
    offsets = np.float32([-4, -2, 2, 4])
    samples = points[:, None] + offsets[None, :, None]*normal
    values = cv2.remap(gray, samples.astype(np.float32), None, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    diff = (values[:, :2]-values[:, 2:]).mean(axis=1)
    return max(np.mean(diff > 9), np.mean(diff < -9))


def clipped_rectangle(q, gray, full_shape, single=False):
    """Keep the best visible right angle and inscribe the missing corner(s).

    Work in native coordinates because the preview was rounded to integer pixels.
    Only a side lying on the scanner boundary can be extended freely.
    """
    h, w = gray.shape
    H, W = full_shape[:2]
    scale = np.array([(W-1)/(w-1), (H-1)/(h-1)])
    margin = 1.6
    distances = np.column_stack((q[:, 1], w-1-q[:, 0], h-1-q[:, 1], q[:, 0]))
    clipped = distances.min(axis=1) <= margin
    if not clipped.any() or clipped.all() or not is_valid_quad(q):
        return None
    bound = (np.maximum(distances, np.roll(distances, -1, axis=0)) <= margin).any(axis=1)
    native = q*scale
    edges = np.roll(native, -1, axis=0)-native
    lengths = np.linalg.norm(edges, axis=1)
    # A perspective photograph with one vertex near the border is not enough.
    support = [0 if bound[i] else _edge_support(gray, q[i], q[(i+1)%4]) for i in range(4)]
    choices = []
    for i in range(4):
        j = (i+1)%4
        if clipped[j] or min(support[i], support[j]) < (.54 if single else .24):
            continue
        error = pair_error(native, i, j)
        if error <= 1.25:
            choices.append((error-.18*(support[i]+support[j]), i, j))
    if not choices:
        return None
    _, i, j = min(choices)
    angles = np.arctan2(edges[:, 1], edges[:, 0])-np.arange(4)*np.pi/2
    angle = np.angle(np.sum((lengths**2*np.exp(1j*angles))[[i, j]]))
    if abs(angle) > np.deg2rad(35):
        return None
    # Reject another clearly visible line inconsistent with a flat print.
    errors = np.abs(np.degrees(np.angle(np.exp(1j*(angles-angle)))))
    if any(e > 2 and s > .5 and not (clipped[k] or clipped[(k+1)%4])
           for k, (e, s) in enumerate(zip(errors, support))):
        return None
    axis = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
    local = native @ axis.T
    extent = np.array([[0, 0], [W-1, 0], [W-1, H-1], [0, H-1]]) @ axis.T
    low, high = extent.min(axis=0), extent.max(axis=0)
    for k in range(4):
        if bound[k]:
            continue
        d = (k+1)%2
        ids = [k, (k+1)%4]
        # Ignore the endpoint deformed by clipping if the other one is intact.
        valid = [idx for idx in ids if not clipped[idx]]
        value = local[valid or ids, d].mean()
        if k not in (i, j):
            # Stop at the nearer endpoint of a slanted dividing edge.
            value = local[ids, d].max() if k in (0, 3) else local[ids, d].min()
        if k in (0, 3):
            low[d] = value
        else:
            high[d] = value
    try:
        fitted = _inscribe(axis, (*low, *high), (W-1, H-1))
    except ValueError:
        return None
    displacement = np.linalg.norm(fitted-native, axis=1).max()
    if displacement < .35 or displacement > .16*lengths.min():
        return None
    result = np.clip(fitted/scale, [0, 0], [w-1, h-1]).astype(np.float32)
    if not is_valid_quad(result) or cv2.contourArea(result) < .83*cv2.contourArea(q):
        return None
    return result


def _trim_gap(gray, rect, neighbours):
    """Stop inside a slanted paper gap when the detector included a neighbouring print."""
    result = rect.copy()
    for i in range(4):
        j = (i+1)%4
        a,b = result[i],result[j]
        if _edge_support(gray,a,b) > .50:
            continue
        v = b-a
        length = np.linalg.norm(v)
        normal = np.float32([-v[1], v[0]])/length
        span = np.linalg.norm(result[(i-1)%4]-a)
        # Look only towards a neighbour immediately across this edge.
        if not any(-span*.045 < cv2.pointPolygonTest(p, tuple((a+b)*.5), True) < span*.05
                   for p in neighbours):
            continue
        offsets = np.arange(0, span*.10, dtype=np.float32)
        if len(offsets)<12:
            continue
        t = np.linspace(.04,.96,100,dtype=np.float32)
        xy = a+t[:,None,None]*v+offsets[None,:,None]*normal
        samples = cv2.remap(gray,xy,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        jumps = samples[:,:-6]-samples[:,6:]
        jumps[samples[:,:-6]<192] = 0
        at = jumps.argmax(axis=1)
        good = jumps.max(axis=1) > 27
        if good.sum()<46:
            continue
        vx,vy,x,y = cv2.fitLine(np.float32([t[good]*length,at[good]]).T.copy(),
                                cv2.DIST_HUBER,0,.01,.01).ravel()
        if abs(vx)<.99:
            continue
        fitted = y+(t*length-x)*vy/vx
        if (np.sum(good & (abs(at-fitted)<3.5))<40 or fitted.min()<4 or
                fitted.max() > span*.092):
            continue
        shift = (fitted.max()+5)*normal
        result[[i,j]] += shift
    return result


def initial_frames(image, candidates, full_shape):
    if not candidates or candidates[0].origin.startswith('Телефон') or candidates[0].curves is not None:
        return candidates
    gray = image if image.ndim==2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    if gray.dtype == np.uint16:
        gray = cv2.convertScaleAbs(gray, alpha=1/257)
    group = candidates[0].origin == 'Фото на скане'
    result = candidates.copy()
    for i, item in enumerate(candidates):
        if item.curves is not None:
            continue
        if not group:
            if i and candidates[0].origin != 'Весь кадр' and not candidates[0].origin.startswith('Бумага'):
                break
            if i > 5 or item.origin.startswith('Телефон'):
                break
            if i and item.origin != 'Контур':
                continue
            if cv2.contourArea(item.corners) < gray.size*.28:
                continue
        rect = clipped_rectangle(item.corners, gray, full_shape, single=not group)
        if rect is None:
            continue
        if group:
            rect = _trim_gap(gray,rect,[p.corners for j,p in enumerate(result) if j!=i])
        # Don't increase the intersection with another print.
        if group and any(cv2.intersectConvexConvex(rect, p.corners)[0] >
                         cv2.intersectConvexConvex(item.corners, p.corners)[0]+.002*cv2.contourArea(rect)
                         for j, p in enumerate(result) if j != i):
            continue
        adjusted = replace(item, corners=rect, original=item.corners)
        if not group:
            return [replace(adjusted, origin='По прямому углу')]+candidates
        result[i] = adjusted
    return result


def face_turns(detector, frame, *, uncertain=0):
    """Choose a quarter turn only when an upright detection clearly wins."""
    bgr = cv2.cvtColor(display_rgb(frame), cv2.COLOR_RGB2BGR)
    votes = []
    for k in range(4):
        view = np.ascontiguousarray(np.rot90(bgr, k))
        detector.setInputSize(view.shape[1::-1])
        faces = detector.detect(view)[1]
        confidences = []
        if faces is not None:
            for face in faces:
                eyes, mouth = face[4:8].reshape(2, 2), face[10:14].reshape(2, 2)
                dx, dy = mouth.mean(axis=0)-eyes.mean(axis=0)
                if min(face[2:4]) >= 12 and dy > abs(dx) and dy > .18*face[3]:
                    confidences.append(float(face[-1]))
        best = max(confidences, default=0.)
        if k == 0 and best >= .91:
            return 0
        votes.append(best + .04*min(2, max(0, sum(c >= .82 for c in confidences)-1)))
    first, second = sorted(votes, reverse=True)[:2]
    if first >= .84 and first-second >= .09:
        return int(np.argmax(votes))
    return uncertain


def initial_turns(image, candidates, report):
    path = ai_pack.directory()/'yunet.onnx'
    turns = {}
    try:
        if not path.is_file():
            return turns
        ai_pack.verify(path, ai_pack.MODELS[path.name][1])
        detector = cv2.FaceDetectorYN.create(str(path), '', (320, 320), .65)
        scan = len(candidates)>1 and candidates[0].origin=='Фото на скане'
        frames = candidates if scan else candidates[:1] or [None]
        report('Ориентация по лицам…')
        for i, frame in enumerate(frames):
            def thumbnail(size):
                if frame is None:
                    return fit_image(image, size)[0]
                return rectify(image, frame.corners, width_limit=size, curves=frame.curves)
            thumb = thumbnail(320)
            k = face_turns(detector, thumb, uncertain=None)
            if k is None:
                # One retry for faint faces or small groups. This contrast boost
                # is local to the detector and never applied to the output.
                large = thumbnail(480)
                gray = cv2.cvtColor(display_rgb(large), cv2.COLOR_RGB2GRAY)
                if np.std(gray) < 42:
                    large = cv2.createCLAHE(2.).apply(gray)
                k = face_turns(detector, large)
            if k:
                turns[i if scan else -1] = k
    except (OSError, ValueError, cv2.error, AttributeError):
        # Optional local model. A missing or incompatible file must not block opening.
        pass
    return turns
