"""Local illumination, luminance detail and chroma cleanup for scanned prints."""
import math

import cv2
import numpy as np


CONTROLS = ('clahe', 'retinex', 'shadows', 'highlights', 'spots')


def validate(data):
    """Check project coordinates before passing them to native drawing functions."""
    def bounded(value, lo, hi):
        return isinstance(value, (int, float)) and math.isfinite(value) and lo <= value <= hi

    if not isinstance(data, dict) or any(not bounded(data.get(k, 0), -100 if k in
            ('shadows', 'highlights') else 0, 100) for k in CONTROLS):
        raise ValueError('Неверные параметры освещения.')
    from grading import validate as validate_grade
    validate_grade(data.get('grade',{}))
    strokes = data.get('brush', [])
    if not isinstance(strokes, list) or len(strokes) > 3000:
        raise ValueError('Неверное количество мазков света.')
    for s in strokes:
        if (not isinstance(s, dict) or not bounded(s.get('radius'), .001, .5)
                or not bounded(s.get('light'), -100, 100) or not bounded(s.get('detail'), 0, 100)
                or not isinstance(s.get('points'), list) or not 1 <= len(s['points']) <= 50000
                or any(not isinstance(p, list) or len(p) != 2 or not all(bounded(v, 0, 1) for v in p)
                       for p in s['points'])):
            raise ValueError('Неверный мазок света.')


def _brush_field(luma, strokes):
    """Composite soft strokes on a fixed-size field. A right drag clears only this layer."""
    h, w = luma.shape
    field = np.zeros_like(luma)
    detail = luma - cv2.GaussianBlur(luma, (0, 0), max(1., min(w, h)*.006))
    for stroke in strokes:
        points = np.rint(np.float32(stroke['points'])*[w-1, h-1]).astype(np.int32)
        radius = max(1, round(min(w, h)*stroke['radius']))
        left, top = np.maximum(points.min(axis=0)-radius, 0)
        right, bottom = np.minimum(points.max(axis=0)+radius+1, [w, h])
        region = np.s_[top:bottom, left:right]
        path = np.ones(field[region].shape, np.uint8)
        path[points[0, 1]-top, points[0, 0]-left] = 0
        cv2.polylines(path, [points-np.int32([left, top])], False, 0, 1)
        weight = np.clip((1.-cv2.distanceTransform(path, cv2.DIST_L2, 5)/radius)*1.5, 0, 1)
        weight *= weight*(3-2*weight)
        correction = 0. if stroke.get('erase') else (
            .003*stroke['light'] + np.clip(detail[region], -.065, .065)*(.016*stroke['detail']))
        field[region] += weight*(correction-field[region])
    return field


def _blur(field, sigma):
    # Bounded work even for the large scale of the multiscale Retinex.
    h, w = field.shape
    step = max(1, round(sigma/4))
    if step == 1:
        return cv2.GaussianBlur(field, (0, 0), max(.5, sigma))
    reduced = cv2.resize(field, (max(1, w//step), max(1, h//step)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(reduced, (0, 0), sigma/step), (w, h))


def _correction(luma, options):
    amount = options.get('clahe', 0)*.01
    delta = np.zeros_like(luma)
    if amount and np.ptp(luma) > .005:
        # Limit the contribution of the paper grain and dust.
        base = cv2.GaussianBlur(luma, (0, 0), .8)
        enhanced = cv2.createCLAHE(clipLimit=2., tileGridSize=(10, 10)).apply(
            np.rint(base*255).astype(np.uint8))
        delta += amount*np.clip(enhanced.astype(np.float32)/255-base, -.20, .20)
    strength = options.get('retinex', 0)*.01
    if strength:
        base = cv2.GaussianBlur(luma, (0, 0), .85)
        log_light = np.log(base+.04)
        detail = np.zeros_like(luma)
        for scale in (.012, .055, .20):
            detail += log_light-np.log(_blur(base, min(luma.shape)*scale)+.04)
        # Preserve the overall tone and protect shadow detail from hard clipping.
        detail -= np.median(detail)
        delta += strength*(.22*np.tanh(detail*.68)+.32*(.5-base))
    if options.get('brush'):
        delta += _brush_field(luma, options['brush'])
    return delta


def _paper_tint(sample, luma):
    # A sepia print has a different tint at different densities. Estimate the
    # normal colour at each density, ignoring small off-colour stains.
    stride = max(1, round(max(luma.shape)/250))
    sample, luma = sample[::stride, ::stride], luma[::stride, ::stride]
    bins = np.minimum((luma*24).astype(int), 23).ravel()
    chroma = (sample-luma[..., None]).reshape(-1, 3)
    centers, values = [], []
    for b in range(24):
        pixels = chroma[bins == b]
        if len(pixels) >= max(12, len(bins)//400):
            centers.append((b+.5)/24)
            values.append(np.median(pixels, axis=0))
    if not centers:
        centers, values = [.5], [np.median(chroma,axis=0)]
    x = np.linspace(0., 1., 1024)
    return np.stack([np.interp(x, centers, c) for c in np.transpose(values)], axis=1).astype(np.float32)


def enhance(image, options):
    """Apply one shared luminance offset in strips, retaining the original bit depth."""
    if not options or not (options.get('brush') or any(options.get(k) for k in CONTROLS)):
        return image
    h, w = image.shape[:2]
    mono = image.ndim == 2
    limit = np.iinfo(image.dtype).max
    scale = min(1., 1200/max(w, h))
    size = (max(1, round(w*scale)), max(1, round(h*scale)))
    sample = cv2.resize(image, size, interpolation=cv2.INTER_AREA).astype(np.float32)/limit
    luma = sample if mono else cv2.cvtColor(sample, cv2.COLOR_RGB2GRAY)
    spots = 0 if mono else options.get('spots', 0)/100
    tint = _paper_tint(sample, luma) if spots else None
    field = _correction(luma, options)
    shadows = options.get('shadows', 0)*.002
    highlights = options.get('highlights', 0)*.002
    out = np.empty_like(image)
    xx = (np.arange(w, dtype=np.float32)+.5)*(size[0]/w)-.5
    for y in range(0, h, 128):
        block = image[y:y+128].astype(np.float32)/limit
        lum = block if mono else cv2.cvtColor(block, cv2.COLOR_RGB2GRAY)
        yy = (np.arange(y, y+len(block), dtype=np.float32)+.5)*(size[1]/h)-.5
        delta = cv2.remap(field, *np.meshgrid(xx, yy), cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        if shadows or highlights:
            delta += shadows*np.maximum(1-1.7*lum, 0)**2 + highlights*np.maximum(1.7*lum-.7, 0)**2
        if tint is not None:
            diff = block-lum[..., None]-tint[np.rint(lum*1023).astype(np.int32)]
            weight = np.clip((np.maximum.reduce([np.abs(diff[..., c]) for c in range(3)])-.022)/.055, 0, 1)
            block -= diff*(spots*weight)[..., None]
        block += delta if mono else delta[..., None]
        out[y:y+128] = np.rint(np.clip(block, 0, 1)*limit).astype(image.dtype)
    return out
