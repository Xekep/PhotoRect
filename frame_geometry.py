"""Keep localized edits attached to the paper when a straight frame changes."""
import cv2
import numpy as np

from photo_core import rotate_point


def reframe(edits, before, after, size, turns):
    """Map normalized edits and native rasters through the common source quad."""
    unit = np.float32([[0,0],[1,0],[1,1],[0,1]])
    matrix = cv2.getPerspectiveTransform(np.float32(after), unit) @ cv2.getPerspectiveTransform(unit, np.float32(before))

    def raster(image, interpolation):
        h, w = image.shape[:2]
        if (w,h)==size and np.array_equal(before, after):
            return image
        pixels = np.diag([size[0]-1, size[1]-1, 1]) @ matrix @ np.diag([1/(w-1), 1/(h-1), 1])
        return cv2.warpPerspective(image, pixels, size, flags=interpolation)

    def points(xy):
        return cv2.perspectiveTransform(np.float32(xy).reshape(-1,1,2), matrix).reshape(-1,2)

    def inside(xy):
        return np.all((xy >= 0) & (xy <= 1), axis=-1)

    def strokes(items):
        out = []
        for item in items:
            if not item.get('points'):
                continue
            xy = points(item['points'])
            keep = inside(xy)
            if not keep.any():
                continue
            stroke = item.copy()
            if item.get('source'):
                anchor = points([item['source']])[0]
                if not inside(anchor):
                    continue
                stroke['source'] = anchor.tolist()
            # Do not join disjoint strokes across the newly cropped area.
            if item.get('kind') == 'lasso':
                out.append(dict(stroke, points=np.clip(xy,0,1).tolist()))
                continue
            for chunk in np.split(xy, np.flatnonzero(keep[:-1] != keep[1:])+1):
                if inside(chunk[0]):
                    out.append(dict(stroke, points=chunk.tolist()))
        return out

    result = edits.copy()
    result['strokes'] = strokes(edits['strokes'])
    if edits['light'].get('brush'):
        result['light'] = dict(edits['light'], brush=strokes(edits['light']['brush']))
    if edits['_mask'] is not None:
        result['_mask'] = raster(edits['_mask'], cv2.INTER_NEAREST)
    if edits['_glare'] is not None:
        image, mask = edits['_glare']
        result['_glare'] = raster(image, cv2.INTER_LINEAR), raster(mask, cv2.INTER_NEAREST)
    if edits['face_levels']:
        levels = []
        for u,v,amount in edits['face_levels']:
            pos = points([rotate_point((u,v),-turns)])[0]
            if inside(pos):
                levels.append([*rotate_point(pos.tolist(), turns), amount])
        result['face_levels'] = levels
        if not levels:
            result['face_strength'] = 0
    return result
