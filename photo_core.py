"""PhotoRect: non-generative, locally executed restoration utilities.

All edits are deterministic classical image operations; inferred pixels produced by
inpainting are NOT authentic archival data. Source files are never overwritten.
"""
from __future__ import annotations

import json
from copy import deepcopy
import light_tools
from monochrome import MonoSettings, convert_color
import os
import tempfile
import struct
import imagecodecs
import math
from pathlib import Path
from typing import Any
import cv2
import numpy as np
from PIL import Image

MAX_PIXELS = 250_000_000
MAX_SIDE = 32766  # OpenCV remap uses signed 16-bit pixel coordinates.
Image.MAX_IMAGE_PIXELS = MAX_PIXELS

# The two JPEG modes share an extension but use different encoders.
FORMATS = {
    'png': ('PNG без потерь', '.png'),
    'lossless': ('JPEG без потерь', '.jpg'),
    'jpeg': ('JPEG', '.jpg'),
    'tiff': ('TIFF без потерь', '.tif'),
    'webp': ('WebP без потерь', '.webp'),
}


def check_size(w, h):
    if min(w, h) <= 0 or w*h > MAX_PIXELS or max(w, h) > MAX_SIDE:
        raise ValueError(f'Размер {w}×{h} выходит за пределы 250 Мп или {MAX_SIDE} пикселей по стороне.')


def _jpeg_frame(stream):
    """Read SOF before decoding. Pillow cannot open 16-bit predictive JPEG."""
    if stream.read(2) != b'\xff\xd8':
        return None
    while stream.read(1) == b'\xff':
        marker = stream.read(1)
        while marker == b'\xff':
            marker = stream.read(1)
        if marker in (b'', b'\xda', b'\xd9'):
            break
        size = int.from_bytes(stream.read(2), 'big')
        if size < 2:
            break
        if marker in (b'\xc0', b'\xc1', b'\xc2', b'\xc3') and size >= 8:
            depth, h, w = struct.unpack('>BHH', stream.read(5))
            check_size(w, h)
            return marker
        stream.seek(size-2, 1)
    return None


def load_rgb(path: str | Path) -> np.ndarray:
    """Decode only after checking dimensions. Composite transparent pixels on white."""
    path = Path(path)
    with path.open('rb') as stream:
        predictive = _jpeg_frame(stream) == b'\xc3'
    orientation = 1
    direct = predictive
    if not predictive:
        with Image.open(path) as im:
            check_size(*im.size)
            orientation = int(im.getexif().get(274, 1))
            direct = im.format=='JPEG' and im.mode in ('RGB','L')
    raw = np.fromfile(path, dtype=np.uint8)
    if direct:
        try:
            arr = imagecodecs.jpeg_decode(raw)
        except (ValueError,RuntimeError):
            if predictive:raise
            direct = False
    if not direct:
        arr = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError('Файл повреждён или формат не поддерживается.')
    del raw
    check_size(arr.shape[1], arr.shape[0])
    if arr.dtype not in (np.uint8, np.uint16):
        raise ValueError('Поддерживаются изображения с глубиной 8/16 бит.')
    if arr.ndim == 3 and not direct:
        if arr.shape[2] == 4:
            maximum = np.iinfo(arr.dtype).max
            opaque = np.empty(arr.shape[:2]+(3,), arr.dtype)
            for y in range(0,len(arr),128):
                part = arr[y:y+128]
                a = part[...,3:].astype(np.float32) / maximum
                opaque[y:y+128] = np.rint(part[...,2::-1]*a + maximum*(1-a))
            arr = opaque
        else:
            # Bound the temporary BGR conversion even on a 250 MP scan.
            for y in range(0,len(arr),128):
                tile=arr[y:y+128]
                tile[...] = cv2.cvtColor(tile,cv2.COLOR_BGR2RGB)
    if orientation == 2:
        arr = arr[:,::-1]
    elif orientation == 3:
        arr = arr[::-1,::-1]
    elif orientation == 4:
        arr = arr[::-1]
    elif orientation == 5:
        arr = arr.swapaxes(0,1)
    elif orientation == 6:
        arr = np.rot90(arr,-1)
    elif orientation == 7:
        arr = arr.swapaxes(0,1)[::-1,::-1]
    elif orientation == 8:
        arr = np.rot90(arr)
    return np.ascontiguousarray(arr)


def _check_extension(path, mode):
    path = Path(path)
    ext = {'.tiff':'.tif', '.jpeg':'.jpg'}.get(path.suffix.lower(),path.suffix.lower())
    if mode not in FORMATS or ext != FORMATS[mode][1]:
        raise ValueError('Расширение файла не совпадает с выбранным форматом.')


def encode_image(image, mode, quality=95, *, source=None, turns=0):
    """Return the actual encoded buffer for both size measurement and saving."""
    ext = FORMATS[mode][1]
    if mode == 'jpeg' and (type(quality) is not int or not 1 <= quality <= 100):
        raise ValueError('Качество JPEG должно быть целым числом от 1 до 100.')
    if mode in ('jpeg','webp') and image.dtype != np.uint8:
        raise ValueError('Для 16 бит выбери PNG, TIFF или JPEG без потерь.')
    if mode == 'lossless':
        colors = dict(colorspace='RGB',outcolorspace='RGB') if image.ndim==3 else {}
        packed = imagecodecs.jpeg_encode(np.ascontiguousarray(image),lossless=True,predictor=1,**colors)
    else:
        params = {
            'png': [cv2.IMWRITE_PNG_COMPRESSION, 8],
            'tiff': [cv2.IMWRITE_TIFF_COMPRESSION, 8],  # Adobe Deflate
            'jpeg': [cv2.IMWRITE_JPEG_QUALITY,quality,cv2.IMWRITE_JPEG_OPTIMIZE,1,
                     cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444],
            'webp': [cv2.IMWRITE_WEBP_QUALITY,101],
        }
        if mode == 'webp' and max(image.shape[:2]) > 16383:
            raise ValueError('Предел WebP — 16 383 пикселя по стороне. Выбери PNG или TIFF.')
        data = image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
        success, packed = cv2.imencode(ext,data,params[mode])
        if not success:
            raise IOError('Не удалось закодировать изображение.')
    if source is not None:
        from scan_metadata import attach
        return attach(packed,image,mode,source,turns)
    return packed


def save_encoded(path, packed, mode):
    _check_extension(path, mode)
    path = Path(path)
    # Avoid truncated outputs on encoding errors or a full disk.
    temporary = tempfile.NamedTemporaryFile(dir=path.parent,delete=False)
    try:
        with temporary:
            temporary.write(packed)
        os.replace(temporary.name,path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def export_image(path, image, mode, quality=95, *, source=None, turns=0):
    _check_extension(path, mode)
    packed = encode_image(image, mode, quality, source=source, turns=turns)
    save_encoded(path, packed, mode)
    return len(packed)


def save_lossless(path: str | Path, image: np.ndarray) -> None:
    mode = {'.png':'png','.tif':'tiff','.tiff':'tiff','.jpg':'lossless',
            '.jpeg':'lossless','.webp':'webp'}.get(Path(path).suffix.lower())
    export_image(path,image,mode)


def display_rgb(image: np.ndarray) -> np.ndarray:
    if image.dtype == np.uint16:
        arr = np.clip((image.astype(np.float32) / 257.0), 0, 255).astype(np.uint8)
    else:
        arr = image
    return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB) if arr.ndim == 2 else arr


def fit_image(image: np.ndarray, max_side: int = 1700) -> tuple[np.ndarray, float]:
    h, w = image.shape[:2]
    scale = min(1., max_side / max(w, h))
    if scale == 1:
        return image.copy(), scale
    return cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))),
                      interpolation=cv2.INTER_AREA), scale


def order_quad(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    center = p.mean(axis=0)
    angles = np.arctan2(p[:, 1] - center[1], p[:, 0] - center[0])
    p = p[np.argsort(angles)]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    if p[1, 0] < p[3, 0]:
        p = p[[0, 3, 2, 1]]
    return p.astype(np.float32)


def is_valid_quad(points: np.ndarray) -> bool:
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    return bool(np.isfinite(p).all() and cv2.isContourConvex(p) and cv2.contourArea(p) > 100)


def output_size(points: np.ndarray, ratio: float | None = None,
                max_pixels: int = MAX_PIXELS) -> tuple[int, int]:
    p = np.asarray(points, dtype=np.float32).reshape(4, 2)
    width = (np.linalg.norm(p[1]-p[0]) + np.linalg.norm(p[2]-p[3])) * .5
    height = (np.linalg.norm(p[3]-p[0]) + np.linalg.norm(p[2]-p[1])) * .5
    width, height = max(16, width), max(16, height)
    if ratio is not None:
        if not .08 < ratio < 12.5:
            raise ValueError('Недопустимые пропорции фотографии.')
        area = width * height
        width, height = math.sqrt(area * ratio), math.sqrt(area / ratio)
    if width * height > max_pixels:
        scale = math.sqrt(max_pixels / (width * height))
        width, height = width*scale, height*scale
    return round(width), round(height)


def straight_curves(points: np.ndarray, samples: int = 65) -> np.ndarray:
    """Create four oriented edge paths with evenly spaced parameters."""
    q = np.asarray(points, np.float32)
    return np.stack([np.linspace(a,b,samples,dtype=np.float32)
                     for a,b in zip(q,np.roll(q,-1,axis=0))])


def is_valid_curves(points: np.ndarray, curves: np.ndarray) -> bool:
    q = np.asarray(points,np.float32)
    edges = np.asarray(curves,np.float32)
    if (edges.ndim!=3 or edges.shape[0]!=4 or edges.shape[2]!=2
            or not 3<=edges.shape[1]<=256 or not np.isfinite(edges).all()):
        return False
    if not is_valid_quad(q) or not np.allclose(edges[:,0],q,atol=.02):
        return False
    if not np.allclose(edges[:,-1],np.roll(q,-1,axis=0),atol=.02):
        return False
    chords = np.roll(q,-1,axis=0)-q
    lengths = np.linalg.norm(chords,axis=1)
    unit = chords/lengths[:,None]
    progress = np.sum((edges-q[:,None,:])*unit[:,None,:],axis=2)
    if np.any(np.diff(progress,axis=1)<=0):
        return False
    normal = np.column_stack([-unit[:,1],unit[:,0]])
    deviation = np.sum((edges-q[:,None,:])*normal[:,None,:],axis=2)
    if np.max(np.abs(deviation)) > .22*min(lengths):
        return False
    # Check the interior mapping on a small grid to reject folded edits.
    u = np.linspace(0,1,17,dtype=np.float32)
    field = _curve_grid(q,edges,u,u)
    horizontal = np.diff(field,axis=1)[:-1]
    vertical = np.diff(field,axis=0)[:,:-1]
    return bool(np.all(horizontal[...,0]*vertical[...,1]-horizontal[...,1]*vertical[...,0]>0))


def _curve_grid(q, curves, u, v):
    """Coons patch: interpolate both pairs of curved boundary paths."""
    t = np.linspace(0,1,curves.shape[1],dtype=np.float32)
    def sample(edge, params):
        return np.column_stack([np.interp(params,t,edge[:,axis]) for axis in range(2)]).astype(np.float32)
    top,bottom = sample(curves[0],u),sample(curves[2,::-1],u)
    left,right = sample(curves[3,::-1],v),sample(curves[1],v)
    u = u[None,:,None]
    v = v[:,None,None]
    across = (1-u)*left[:,None,:]+u*right[:,None,:]
    down = (1-v)*top[None,:,:]+v*bottom[None,:,:]
    linear_top = (1-u)*q[0]+u*q[1]
    linear_bottom = (1-u)*q[3]+u*q[2]
    return across+down-((1-v)*linear_top+v*linear_bottom)


def _rectify_curves(image, q, curves, width, height):
    if not is_valid_curves(q,curves):
        raise ValueError('Недопустимая геометрия кривых краёв.')
    # Limit intermediate coordinate maps to a few rows at a time so exports
    # of large scans do not require multiple full-resolution float arrays.
    result = np.empty((height,width)+image.shape[2:],dtype=image.dtype)
    u = np.linspace(0,1,width,dtype=np.float32)
    v = np.linspace(0,1,height,dtype=np.float32)
    for start in range(0,height,256):
        stop = min(height,start+256)
        grid = _curve_grid(q,curves,u,v[start:stop])
        result[start:stop] = cv2.remap(image,grid[...,0],grid[...,1],cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
    return result


def rectify(image: np.ndarray, points: np.ndarray, ratio: float | None = None,
            *, width_limit: int | None = None, curves: np.ndarray | None = None) -> np.ndarray:
    if not is_valid_quad(points):
        raise ValueError('Углы должны образовывать выпуклый четырёхугольник.')
    if ratio is None and curves is None:
        ih,iw=image.shape[:2]
        frame=np.float32([[0,0],[iw-1,0],[iw-1,ih-1],[0,ih-1]])
        if np.allclose(points,frame,rtol=0,atol=.005):
            return fit_image(image,width_limit)[0] if width_limit else image
    w, h = output_size(points, ratio)
    if width_limit and max(w, h) > width_limit:
        scale = width_limit / max(w, h)
        w, h = max(2, round(w*scale)), max(2, round(h*scale))
    check_size(w,h)
    if curves is not None:
        return _rectify_curves(image,np.asarray(points,np.float32),np.asarray(curves,np.float32),w,h)
    if ratio is None and not width_limit:
        # For rectangular scans sample at one native pixel per output pixel.
        # Rounding width and height independently must not stretch the image.
        q=np.asarray(points,np.float64)
        dx,dy=q[1]-q[0],q[3]-q[0]
        length=np.linalg.norm(dx)
        u=dx/length
        v=np.array([-u[1],u[0]])
        if (np.linalg.norm(q[0]+q[2]-q[1]-q[3])<.01 and
                abs(dy@u)<.01 and dy@v>=h-1 and length>=w-1):
            start=q.mean(axis=0)-.5*((w-1)*u+(h-1)*v)
            if abs(u[1])<1e-8:
                start=np.rint(start)
            return cv2.warpAffine(image,np.column_stack((u,v,start)),(w,h),
                                  flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE)
    dest = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    matrix = cv2.getPerspectiveTransform(np.asarray(points, np.float32), dest)
    return cv2.warpPerspective(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def detect_photo_quad(image: np.ndarray) -> tuple[np.ndarray, bool, str]:
    """Rank segmented contours and independent straight-side proposals."""
    from border_detector import detect_photo_quad_improved
    return detect_photo_quad_improved(image)


def photo_quad_candidates(image: np.ndarray, maximum: int = 5):
    from border_detector import photo_quad_candidates as proposals
    return proposals(image, maximum=maximum)


def correct_illumination(image: np.ndarray, strength: float = 0.) -> np.ndarray:
    """Optional low-frequency flat-field correction, globally brightness-neutral.

    It may flatten real shadows. Always off by default.
    """
    strength = float(np.clip(strength, 0., 1.))
    if strength == 0:
        return image.copy()
    orig_type = image.dtype
    maxval = 65535. if orig_type == np.uint16 else 255.
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    small, _ = fit_image(gray, 480)
    small_f = small.astype(np.float32) / maxval
    sigma = max(9, min(small.shape[:2]) * .2)
    field_small = cv2.GaussianBlur(small_f, (0,0), sigmaX=sigma, sigmaY=sigma)
    valid = field_small[field_small > .03]
    if not valid.size:
        return image.copy()
    reference = float(np.median(valid))
    result = np.empty_like(image)
    # Interpolate one strip at a time, using global pixel centres at seams.
    x = ((np.arange(w,dtype=np.float32)+.5)*field_small.shape[1]/w)-.5
    for y in range(0,h,128):
        ys = (np.arange(y,min(y+128,h),dtype=np.float32)+.5)*field_small.shape[0]/h-.5
        field = cv2.remap(field_small,*np.meshgrid(x,ys),cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)
        factor = (1-strength)+strength*np.clip(reference/np.maximum(field,.06),.73,1.27)
        block = image[y:y+128].astype(np.float32)
        block *= factor[:,:,None] if image.ndim==3 else factor
        result[y:y+128] = np.clip(np.rint(block),0,maxval)
    return result


def recover_faded(image, strength):
    """Stretch faded tones gently, with soft shoulders and a shared RGB gain."""
    strength=float(np.clip(strength,0,1))
    if not strength:return image
    h,w=image.shape[:2]
    small=fit_image(image,1200)[0]
    mono=image.ndim==2
    limit=np.iinfo(image.dtype).max
    sample=small.astype(np.float32)/limit
    lum=sample if mono else cv2.cvtColor(sample,cv2.COLOR_RGB2GRAY)
    # Ignore most of the paper edge and rare specks in the tone statistics.
    dy,dx=lum.shape[0]//30,lum.shape[1]//30
    inside=lum[dy:len(lum)-dy,dx:lum.shape[1]-dx]
    lo,hi=np.percentile(inside,[.35,99.65]).astype(np.float32)
    if hi-lo<.025:return image
    gain=min(3.5,.88/(hi-lo))
    center=(lo+hi)*.5
    local=cv2.GaussianBlur(lum,(0,0),max(1.,min(lum.shape)*.015))
    local=cv2.resize(local,(w,h),interpolation=cv2.INTER_LINEAR)
    tint=0.
    if not mono:
        rgb=sample.reshape(-1,3)
        offset=np.median(rgb[::8],axis=0)
        # A near-monochrome print often has an almost constant paper tint.
        chroma=rgb[::8]-lum.ravel()[::8,None]
        if np.percentile(np.std(chroma,axis=0),90)<.045:
            tint=offset-np.dot(offset,np.float32([.299,.587,.114]))
    out=np.empty_like(image)
    for y in range(0,h,128):
        tile=image[y:y+128].astype(np.float32)/limit
        light=tile if mono else cv2.cvtColor(tile,cv2.COLOR_RGB2GRAY)
        detail=np.clip(light-local[y:y+128],-.06,.06)
        mapped=(light-center+.32*detail)*gain+.5
        mapped=np.where(mapped<.08,.0064/np.maximum(.08,.16-mapped),mapped)
        mapped=np.where(mapped>.92,1-.0064/np.maximum(.08,mapped-.84),mapped)
        if not mono:
            mapped=mapped[:,:,None]+(tile-light[:,:,None]-tint)*min(1.1,gain)
        out[y:y+128]=np.rint(np.clip(tile+(mapped-tile)*strength,0,1)*limit)
    return out


class ToneCache:
    """One immutable source and at most two bounded intermediates for one view."""
    def __init__(self):
        self.source=self.key=self.lit=self.color_key=self.colored=None


def adjust_photo(image: np.ndarray, grayscale: bool | str | MonoSettings = False, contrast: float = 1.,
                 brightness: float = 0., illumination: float = 0., fade: float = 0.,
                 light: dict | None = None, *, cache=None, region=None) -> np.ndarray | None:
    # A region always uses global illumination statistics. A cold spatial stage
    # returns None, so the UI can show a proxy while the native frame is prepared.
    import color_tools
    original=image
    opts=dict(light or {})
    grade=dict(opts.pop('grade',{}))
    auto=grade.pop('auto',{})
    lift=auto.get('strength',0) if auto.get('mode')=='rescue' else 0
    ripple=grade.pop('ripple',0)
    color={k:grade.pop(k) for k in color_tools.COLOR if k in grade}
    if grayscale:opts.pop('spots',None)
    # Separate curves from global lighting, but keep one high precision LUT for
    # exposure + curves when no spatial correction falls between them.
    spatial=bool(illumination or fade or opts.get('brush') or any(opts.get(k) for k in light_tools.CONTROLS))
    early={k:v for k,v in grade.items() if k in ('ev','warmth','tint')} if spatial else {}
    curves={k:v for k,v in grade.items() if k not in early}
    key=(illumination,fade,opts,early,lift,ripple)
    color_key=(curves,color)
    valid=cache is not None and cache.source is original and key==cache.key
    if region is not None:
        if valid and cache.color_key==color_key and cache.colored is not None:
            image=cache.colored[region]
        elif valid and cache.lit is not None:
            image=_color(cache.lit[region],curves,color)
        elif spatial or lift or ripple:
            return None
        else:
            image=_color(original[region],curves,color)
    elif valid and cache.color_key==color_key and cache.colored is not None:
        image=cache.colored
    else:
        lit=cache.lit if valid and cache.lit is not None else _lighting(image,illumination,fade,opts,early,lift,ripple)
        image=_color(lit,curves,color)
        if cache is not None and original.nbytes<=96*1024**2:
            cache.source,cache.key=original,deepcopy(key)
            cache.lit=lit
            cache.color_key=deepcopy(color_key)
            cache.colored=image if lit is original or image is lit or original.nbytes<=48*1024**2 else None
    if grayscale:
        image = convert_color(image, 'neutral' if grayscale is True else grayscale)
    if contrast == 1. and brightness == 0:
        return image.copy() if cache is None and image is original else image
    maxval = 65535. if image.dtype == np.uint16 else 255.
    factor = maxval / 255.
    result = np.empty_like(image)
    for y in range(0,len(image),128):
        block = image[y:y+128].astype(np.float32)
        block *= contrast
        block += brightness*factor
        result[y:y+128] = np.clip(block,0,maxval)
    return result


def _lighting(image,illumination,fade,options,early,lift,ripple):
    if lift or ripple:
        from dark_scan import recover
        image=recover(image,lift,ripple)
    if early:
        from grading import apply
        image=apply(image,early)
    if illumination:
        image=correct_illumination(image,illumination)
    if fade:
        image=recover_faded(image,fade)
    if options:
        image=light_tools.enhance(image,options)
    return image


def _color(image,curves,color):
    if curves:
        from grading import apply
        image=apply(image,curves)
    if color:
        from color_tools import mix
        image=mix(image,color)
    return image


def suggest_scratch_mask(image: np.ndarray, sensitivity: int = 50) -> np.ndarray:
    """Untrusted candidate mask: line structures can be genuine face/hair detail."""
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image
    if gray.dtype == np.uint16:
        gray = cv2.convertScaleAbs(gray,alpha=1/257)
    h,w = gray.shape
    k = min(17, max(5, round(min(h,w)/220) | 1))
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k,k))
    top = cv2.morphologyEx(gray,cv2.MORPH_TOPHAT,element)
    black = cv2.morphologyEx(gray,cv2.MORPH_BLACKHAT,element)
    threshold = round(np.interp(np.clip(sensitivity,0,100),[0,100],[68,24]))
    light = ((top>threshold)&(gray>125)).astype(np.uint8)*255
    dark = ((black>threshold)&(gray<125)).astype(np.uint8)*255
    length = max(7, min(27, round(min(h,w)/130)))
    directions = [np.ones((1,length),np.uint8), np.ones((length,1),np.uint8)]
    for reverse in (False,True):
        d = np.zeros((length,length),np.uint8)
        for i in range(length):
            d[i, length-1-i if reverse else i] = 1
        directions.append(d)
    result = np.zeros((h,w),np.uint8)
    for binary in (light,dark):
        supported = np.zeros_like(binary)
        for kernel in directions:
            supported |= cv2.morphologyEx(binary,cv2.MORPH_OPEN,kernel)
        result |= binary & cv2.dilate(supported,np.ones((3,3),np.uint8))
    return result


def draw_strokes(shape: tuple[int,int], strokes: list[dict], auto: np.ndarray | None = None) -> tuple[np.ndarray,list[dict]]:
    """Rasterize normalized vector mask edits at ANY resolution.

    This avoids rescaling a low-resolution brush mask at export.
    """
    h,w = shape
    result = auto.copy() if auto is not None else np.zeros((h,w),np.uint8)
    clones = []
    for stroke in strokes:
        if stroke.get('kind') in ('clone','heal'):
            clones.append(stroke)
            continue
        pts = stroke.get('points', [])
        if not pts:
            continue
        radius = max(1,round(float(stroke.get('radius',.002))*min(w,h)))
        color = 255 if stroke.get('kind') == 'paint' else 0
        xy = [(round(np.clip(x,0,1)*(w-1)),round(np.clip(y,0,1)*(h-1))) for x,y in pts]
        if stroke.get('kind')=='lasso':
            if len(xy)>=3:cv2.fillPoly(result,[np.int32(xy)],255)
            continue
        cv2.circle(result,xy[0],radius,color,-1,cv2.LINE_8)
        for p,q in zip(xy,xy[1:]):
            cv2.line(result,p,q,color,max(1,2*radius),cv2.LINE_8)
            cv2.circle(result,q,radius,color,-1,cv2.LINE_8)
    return result, clones



def rotate_result(image, turns):
    """Quarter turns are lossless views. Export codecs handle packed pixels."""
    return np.rot90(image, turns) if turns % 4 else image


def rotate_point(point, turns):
    """Normalized coordinates, with (0, 0) in the top left."""
    x,y = point
    for _ in range(turns % 4):
        x,y = y,1-x
    return [x,y]


def zoom_anchor(mapping, displayed, cursor, fitted):
    """Return canvas and relative image coordinates in the *displayed* orientation."""
    x0,y0,scale,sx,sy,w,h=mapping
    dw,dh=displayed
    x,y=cursor
    if not (x0<=x<x0+dw and y0<=y<y0+dh):
        return None
    # An integer canvas coordinate denotes the centre of one screen pixel.
    # Fit uses a reduced preview rounded independently on each axis.
    dx,dy=x-x0+.5,y-y0+.5
    if fitted:
        return x,y,dx/dw,dy/dh
    return x,y,(sx+dx/scale)/w,(sy+dy/scale)/h


def zoom_viewport(size, canvas, zoom, center, anchor=None):
    """Clip the drawn bitmap, keeping any margin needed to anchor a border pixel."""
    def axis(i):
        length=size[i]
        span=max(1,(canvas[i]-8)//zoom)
        pad=(canvas[i]-span*zoom)//2
        if anchor is None:
            start=round(center[i]*length-span/2)
        else:
            start=int(anchor[i+2]*length)-(anchor[i]-pad)//zoom
        # Keep at least half of the viewport over the photo (or its centre
        # reachable for a small photo). No off-image pixels are sampled.
        start=max(-(span//2),min(length-(span+1)//2,start))
        first=max(0,start)
        count=min(length,start+span)-first
        return pad+(first-start)*zoom,first,count,(start+span/2)/length

    x0,sx,tw,cx=axis(0)
    y0,sy,th,cy=axis(1)
    return x0,y0,sx,sy,tw,th,[cx,cy]


def result_viewport(shape, rect, turns):
    """Map a rotated viewport back to an unrotated mask without a full copy."""
    h,w = shape[:2]
    x,y,dx,dy = rect
    return ((x,y,dx,dy), (w-y-dy,x,dy,dx),
            (w-x-dx,h-y-dy,dx,dy), (y,h-x-dx,dy,dx))[turns % 4]


def draw_strokes_crop(full_shape: tuple[int,int], rect: tuple[int,int,int,int],
                      strokes: list[dict], auto_crop: np.ndarray | None = None) -> np.ndarray:
    """Rasterize mask only in requested viewport, with native-resolution brush sizes."""
    full_h,full_w=full_shape
    x0,y0,width,height=rect
    mask=auto_crop.copy() if auto_crop is not None else np.zeros((height,width),np.uint8)
    if mask.shape!=(height,width):
        raise ValueError('Размеры автомаски и области не совпадают.')
    for stroke in strokes:
        if stroke.get('kind') in ('clone','heal'):
            continue
        pts=stroke.get('points',[])
        if not pts:
            continue
        radius=max(1,round(float(stroke.get('radius',.002))*min(full_w,full_h)))
        c=255 if stroke.get('kind')=='paint' else 0
        xy=[(round(np.clip(x,0,1)*(full_w-1))-x0,
             round(np.clip(y,0,1)*(full_h-1))-y0) for x,y in pts]
        # Reject strokes outside crop with a margin, unless a segment crosses it.
        if max(p[0] for p in xy)<-radius or min(p[0] for p in xy)>=width+radius or \
           max(p[1] for p in xy)<-radius or min(p[1] for p in xy)>=height+radius:
            continue
        if stroke.get('kind')=='lasso':
            if len(xy)>=3:cv2.fillPoly(mask,[np.int32(xy)],255)
            continue
        cv2.circle(mask,xy[0],radius,c,-1)
        for p,q in zip(xy,xy[1:]):
            cv2.line(mask,p,q,c,2*radius)
            cv2.circle(mask,q,radius,c,-1)
    return mask

def apply_clones(image: np.ndarray, clones: list[dict]) -> np.ndarray:
    if not clones:
        return image
    result = image.copy()
    h,w = image.shape[:2]
    for stroke in clones:
        points = stroke.get('points',[])
        anchor = stroke.get('source')
        if not points or not anchor:
            continue
        radius = max(1,round(float(stroke.get('radius',.002))*min(w,h)))
        x0,y0 = points[0]
        sx,sy = anchor
        dx = round((x0-sx)*(w-1))
        dy = round((y0-sy)*(h-1))
        if abs(dx)>=w or abs(dy)>=h:
            continue
        xy = [(round(np.clip(x,0,1)*(w-1)),round(np.clip(y,0,1)*(h-1))) for x,y in points]
        # Intersect the two rectangles first. Never build full-size coordinate
        # grids, even when cloning across the diagonal of a large scan.
        margin=radius+max(4,radius//2) if stroke.get('kind')=='heal' else radius
        x_min = max(0, dx, min(p[0] for p in xy)-margin)
        x_max = min(w, w+dx, max(p[0] for p in xy)+margin+1)
        y_min = max(0, dy, min(p[1] for p in xy)-margin)
        y_max = min(h, h+dy, max(p[1] for p in xy)+margin+1)
        if x_min>=x_max or y_min>=y_max:continue
        mask = np.zeros((y_max-y_min,x_max-x_min),np.uint8)
        local = [(x-x_min,y-y_min) for x,y in xy]
        cv2.circle(mask,local[0],radius,255,-1)
        for a,b in zip(local,local[1:]):
            cv2.line(mask,a,b,255,2*radius)
            cv2.circle(mask,b,radius,255,-1)
        src=image[y_min-dy:y_max-dy,x_min-dx:x_max-dx]
        dst=result[y_min:y_max,x_min:x_max]
        heal=stroke.get('kind')=='heal'
        feather=max(0.,min(1.,float(stroke.get('feather',0))))
        if not heal and not feather:
            cv2.copyTo(src,mask,dst)
            continue
        # Only blend within the painted region. Estimate local illumination
        # from a clean ring, excluding the actual defect from the estimate.
        from restoration import transfer
        transfer(src,dst,mask,radius,feather,heal)
    return result


def inpaint_image(image: np.ndarray, mask: np.ndarray, radius: float = 2.2,
                  method: str = 'telea') -> np.ndarray:
    if mask.shape != image.shape[:2]:
        raise ValueError('Размер маски должен совпадать с размером снимка.')
    if not mask.any():
        return image.copy()
    if method=='lama':
        from restoration import remove
        return remove(image,mask,lambda _:None)
    if method=='biharmonic':
        from retouch import biharmonic
        return biharmonic(image,mask)
    mode = cv2.INPAINT_TELEA if method == 'telea' else cv2.INPAINT_NS
    if image.ndim == 3 and image.dtype == np.uint16:
        # OpenCV's color inpaint only supports uint8; preserve 16 bits by processing channels separately.
        planes = [cv2.inpaint(np.ascontiguousarray(image[:,:,c]),mask,radius,mode)
                  for c in range(3)]
        return np.stack(planes,axis=2)
    return cv2.inpaint(np.ascontiguousarray(image),np.ascontiguousarray(mask),radius,mode)


def apply_repairs(image: np.ndarray, strokes: list[dict], auto_mask: np.ndarray | None,
                  method: str='telea', radius: float=2.2, report=lambda _:None) -> tuple[np.ndarray, np.ndarray]:
    mask, clones = draw_strokes(image.shape[:2],strokes,auto_mask)
    if method=='lama' and mask.any():
        from restoration import remove
        repaired = remove(image,mask,report)
    else:
        repaired = inpaint_image(image,mask,radius,method) if mask.any() else image.copy()
    return apply_clones(repaired,clones),mask


def find_glare_replacements(base: np.ndarray, alternate: np.ndarray,
                            threshold: int = 38) -> tuple[np.ndarray,np.ndarray,float]:
    """Align a second corrected shot, propose conservative replacement areas.

    Returns aligned alternate, binary proposal mask, ECC quality.
    The output is a proposal, not an automatic edit.
    """
    a = cv2.cvtColor(display_rgb(base),cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(display_rgb(alternate),cv2.COLOR_RGB2GRAY)
    h,w = a.shape
    if b.shape != a.shape:
        alternate = cv2.resize(alternate,(w,h),interpolation=cv2.INTER_CUBIC)
        b = cv2.resize(b,(w,h),interpolation=cv2.INTER_AREA)
    factor = min(1.,900/max(w,h))
    ws,hs = max(40,round(w*factor)), max(40,round(h*factor))
    pa = cv2.resize(a,(ws,hs),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    pb = cv2.resize(b,(ws,hs),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    warp = np.eye(2,3,dtype=np.float32)
    try:
        # Ignore near-white reference highlights while registering the real photo.
        valid=((pa < .90) & (pa > .025)).astype(np.uint8)*255
        quality, mat = cv2.findTransformECC(pa,pb,warp,cv2.MOTION_AFFINE,
                                            (cv2.TERM_CRITERIA_COUNT|cv2.TERM_CRITERIA_EPS,100,1e-5),
                                            valid, 5)
    except cv2.error as exc:
        raise ValueError('Снимки не удалось совместить. Сфотографируй их без сдвига или исправь углы.') from exc
    if quality < .68:
        raise ValueError(f'Снимки совмещаются ненадёжно (точность {quality:.2f}).')
    full_mat = mat.copy()
    full_mat[:,2] /= factor
    aligned = cv2.warpAffine(alternate,full_mat,(w,h), flags=cv2.INTER_CUBIC|cv2.WARP_INVERSE_MAP,
                             borderMode=cv2.BORDER_REFLECT)
    a_gray = a.astype(np.float32)
    z = cv2.cvtColor(display_rgb(aligned),cv2.COLOR_RGB2GRAY).astype(np.float32)
    # Only compare candidate highlights, not entire photograph.
    # Normalize alternate's global brightness so the darker exposure is not chosen everywhere.
    delta = np.median(a_gray) - np.median(z)
    z_norm = np.clip(z+delta,0,255)
    diff = a_gray-z_norm
    binary = ((a_gray>185)&(diff>threshold)&(z_norm<245)).astype(np.uint8)*255
    binary = cv2.morphologyEx(binary,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    return aligned,binary,float(quality)


def composite_glare(base: np.ndarray, aligned: np.ndarray, mask: np.ndarray,
                    feather: int=5) -> np.ndarray:
    if base.shape != aligned.shape or mask.shape != base.shape[:2]:
        raise ValueError('Размеры кадров и маски должны совпадать.')
    if not mask.any():
        return base.copy()
    opacity = cv2.GaussianBlur((mask>0).astype(np.float32),(0,0),max(1,feather))
    opacity *= (mask>0).astype(np.float32)  # do not touch pixels outside confirmed region
    if base.ndim == 3:
        opacity = opacity[:,:,None]
    maxval = 65535 if base.dtype == np.uint16 else 255
    return np.clip(base.astype(np.float32)*(1-opacity)+aligned.astype(np.float32)*opacity,
                   0,maxval).astype(base.dtype)


def save_project(path: str | Path, data: dict[str,Any]) -> None:
    path = Path(path)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, mode='w', encoding='utf-8', delete=False)
    try:
        with temporary:
            json.dump(data, temporary, ensure_ascii=False, indent=2)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def load_project(path: str | Path) -> dict[str,Any]:
    path = Path(path)
    return validate_project(json.loads(path.read_text(encoding='utf-8')))


def validate_project(obj):
    if not isinstance(obj,dict) or obj.get('version') != 2:
        raise ValueError('Неизвестный формат проекта.')
    frames=obj.get('scan_frames',[])
    if not isinstance(frames,list) or len(frames)>32:
        raise ValueError('Неверное количество рамок.')
    _validate_edits(obj)
    for frame in frames:
        if not isinstance(frame,dict):
            raise ValueError('Неверная рамка.')
        if 'edits' in frame:
            _validate_edits(frame['edits'])
    return obj


def _validate_edits(obj):
    if not isinstance(obj,dict) or '_glare' in obj or '_mask' in obj:
        raise ValueError('Некорректные правки фотографии.')
    MonoSettings.from_project(obj)
    light_tools.validate(obj.get('light',{}))
    variants=obj.get('variants',{})
    if not isinstance(variants,dict) or set(variants)-{'A','B','C'} or obj.get('variant','A') not in ('A','B','C'):
        raise ValueError('Неверные варианты обработки.')
    if variants:
        from grade_ui import validate_look
        for look in variants.values():validate_look(look)
    detail=obj.get('scan_strength',0)
    if type(detail) is not int or not 0<=detail<=100:
        raise ValueError('Неверная сила фильтра «Детали скана».')
    faces=obj.get('face_levels',[])
    if (not isinstance(faces,list) or len(faces)>500 or any(
            not isinstance(row,list) or len(row)!=3 or
            not all(isinstance(n,(int,float)) and 0<=n<=bound for n,bound in zip(row,(1,1,100)))
            for row in faces)):
        raise ValueError('Неверные параметры восстановления лиц.')
    if len(obj.get('strokes',[]))>3000:
        raise ValueError('Слишком много ретуширующих штрихов.')
    for stroke in obj.get('strokes',[]):
        if stroke.get('kind') not in ('paint','erase','clone','heal','lasso') or len(stroke.get('points',[]))>50000:
            raise ValueError('Некорректные данные кисти.')
