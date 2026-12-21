"""Worker-side operations. No access to Tk variables, widgets or the event loop."""
from dataclasses import dataclass, field
from copy import copy
from typing import NamedTuple
from pathlib import Path
import base64

import cv2
import numpy as np

from photo_core import (ToneCache, adjust_photo, apply_repairs, composite_glare, fit_image,
                        is_valid_curves, is_valid_quad, load_rgb, photo_quad_candidates,
                        rectify)
from border_detector import QuadProposal


RATIOS = {
    'По контуру': None, '10×15 вертикально': 2/3, '10×15 горизонтально': 3/2,
    '3:4': 3/4, '4:3': 4/3, '1:1': 1, 'Свои пропорции': 'custom'
}


def aspect_ratio(label, width, height):
    ratio = RATIOS[label]
    if ratio != 'custom':
        return ratio
    a, b = float(width), float(height)
    if a <= 0 or b <= 0 or not .08 < a/b < 12.5:
        raise ValueError('Недопустимые пропорции фотографии.')
    return a/b


def encode_masks(data, report):
    for entry in [data]+[f['edits'] for f in data.get('scan_frames', []) if 'edits' in f]:
        mask = entry.pop('_mask', None)
        if mask is not None:
            report('Сжатие маски…')
            entry['auto_mask_png'] = base64.b64encode(cv2.imencode('.png', mask)[1]).decode('ascii')


def decode_mask(data):
    encoded = data.pop('auto_mask_png', None)
    if not encoded:
        return
    raw = np.frombuffer(base64.b64decode(encoded, validate=True), dtype=np.uint8)
    mask = cv2.imdecode(raw, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError('Ошибка чтения маски.')
    data['_mask'] = mask


def tone_settings(data):
    from monochrome import MonoSettings
    mono = MonoSettings.from_project(data) if data else MonoSettings('color')
    tone = (mono if mono.mode != 'color' else False, data.get('contrast',100)/100,
            data.get('brightness',0), data.get('illumination',0)/100, data.get('fade',0)/100)
    return (*tone, data['light']) if data.get('light') else tone


class FinishOptions(NamedTuple):
    faces: int | list
    colorize: bool
    upscale: bool
    scan_strength: int

    def models(self):
        return {name for name, enabled in zip(('gfpgan', 'ddcolor', 'realesrgan', 'noise'), self) if enabled}


def finish_options(data):
    faces = data.get('face_levels') or data.get('face_strength', 0)
    if isinstance(faces, list) and not any(row[2] for row in faces):
        faces = 0
    return FinishOptions(faces, data.get('colorize', False), data.get('upscale', False),
                         data.get('scan_strength', 0))


def render_frame(src, frame, factor, turns, edits, report, *, active_plan=None):
    """Build and release the native-resolution buffers one print at a time."""
    import retouch
    from photo_core import rotate_result
    ratio = aspect_ratio(edits.get('ratio','По контуру'), edits.get('custom_w','10'), edits.get('custom_h','15'))
    curves = frame.curves*factor if frame.curves is not None else None
    plan = RenderPlan(src, frame.corners*factor, curves, ratio, tone_settings(edits),
                      edits.get('_glare') if edits.get('glare_enabled') else None,
                      edits.get('strokes', []), edits.get('_mask') if edits.get('auto_approved') else None,
                      retouch.METHODS[edits.get('method','Telea')], edits.get('inpaint_radius',2.2),
                      noise=edits.get('noise',0))
    if active_plan is not None:
        plan.reuse(active_plan)
    image = rotate_result(plan.repaired(report), turns)
    del plan
    options = finish_options(edits)
    if any(options):
        import restoration
        image = restoration.finish_image(image, *options, report)
    return image


def read_source(path, report, project=None, *, source=None):
    if source is None:
        report('Загрузка изображения…')
        source=load_rgb(path)
    if min(source.shape[:2])<50:
        raise ValueError('Изображение слишком маленькое.')
    report('Подготовка предпросмотра…')
    if project and (turns:=int(project.get('rotate',0))%4):
        source=np.rot90(source,turns).copy()
    small,_=fit_image(source,1900)
    if not project:
        report('Поиск границ фотографий…')
        from scan_auto import initial_frames, initial_turns
        frames=initial_frames(small,photo_quad_candidates(small,maximum=32),source.shape)
        return source,small,(frames,initial_turns(small,frames,report))
    h,w=small.shape[:2]
    q=(np.asarray(project['quad_normalized'],np.float64).reshape(4,2)*[w,h]).astype(np.float32)
    if not is_valid_quad(q):
        raise ValueError('Недопустимые координаты углов в проекте.')
    saved=project.get('curves_normalized')
    curves=None if saved is None else (np.asarray(saved,np.float64)*[w,h]).astype(np.float32)
    if curves is not None and not is_valid_curves(q,curves):
        raise ValueError('Недопустимые кривые края в проекте.')
    decode_mask(project)
    frames=[]
    index=int(project.get('scan_index',0))
    saved_frames=project.get('scan_frames',[])
    if len(saved_frames)>32 or not 0<=index<max(1,len(saved_frames)):
        raise ValueError('Неверная нумерация снимков в проекте.')
    for frame in saved_frames:
        corners=(np.asarray(frame['quad']).reshape(4,2)*[w,h]).astype(np.float32)
        edges=frame.get('curves')
        if edges is not None:edges=(np.asarray(edges)*[w,h]).astype(np.float32)
        if not is_valid_quad(corners) or (edges is not None and not is_valid_curves(corners,edges)):
            raise ValueError('Недопустимые координаты на скане.')
        if 'edits' in frame:
            decode_mask(frame['edits'])
        frames.append(QuadProposal(corners,3.,.85,'Фото на скане',edges))
    return source,small,(q,curves,frames,index)


def _same_pixels(a, b):
    # Folder reviews decode arrays from disk. Interactive edits normally share them.
    return a is b or (a is not None and b is not None and a.dtype == b.dtype and np.array_equal(a,b))


@dataclass
class RenderPlan:
    source: np.ndarray
    quad: np.ndarray
    curves: np.ndarray | None
    ratio: float | None
    tone: tuple
    glare: tuple | None
    strokes: list
    mask: np.ndarray | None
    method: str
    radius: float
    rect: np.ndarray | None = None
    base: np.ndarray | None = None

    noise: int = 0
    filtered: np.ndarray | None = None  # SCUNet prediction at 100%, before blending
    restored: np.ndarray | None = None  # after repairs, before any colour correction

    before_cache: ToneCache = field(default_factory=ToneCache)
    after_cache: ToneCache = field(default_factory=ToneCache)

    def reuse(self, previous):
        # Plans hold detached strokes and immutable source, glare and mask arrays.
        # Only upstream dependencies decide whether a costly stage can be shared.
        if (previous is None or previous.source is not self.source or
                self.ratio != previous.ratio or not np.array_equal(self.quad, previous.quad)
                or not np.array_equal(self.curves, previous.curves)):
            return
        if previous.rect is not None:
            self.rect = previous.rect
        if (self.glare is None) != (previous.glare is None) or (
                self.glare is not None and any(not _same_pixels(x,y) for x,y in zip(self.glare,previous.glare))):
            return
        self.filtered = previous.filtered
        self.before_cache = copy(previous.before_cache)
        if (self.noise == previous.noise and _same_pixels(self.mask,previous.mask) and
                self.method == previous.method and self.radius == previous.radius and
                self.strokes == previous.strokes):
            self.restored = previous.restored
            self.after_cache = copy(previous.after_cache)

    def geometry(self, report):
        if self.rect is None:
            report('Выравнивание в полном разрешении…')
            self.rect=rectify(self.source,self.quad,self.ratio,curves=self.curves)
        return self.rect

    def original(self, report):
        image=self.geometry(report)
        if self.glare is None:return image
        report('Обработка бликов…')
        return composite_glare(image,*self.glare)

    def has_repairs(self):
        return bool(self.noise or self.strokes or self.mask is not None or self.glare is not None)

    def grade(self, image, report, cache=None):
        if self.tone in ((False,1.,0,0.),(False,1.,0,0.,0.)):
            return image
        report('Коррекция света и цвета…')
        return adjust_photo(image,*self.tone,cache=cache)

    def adjusted(self, report):
        # The Before/Mask view never requires neural inference.
        if self.base is None:
            self.base=self.grade(self.original(report),report,self.before_cache)
        return self.base

    def restore(self, report):
        if self.restored is not None:
            return self.restored
        image=self.original(report)
        if self.mask is not None and self.mask.shape!=image.shape[:2]:
            raise ValueError('Размер маски не совпадает с рамкой. Проверь границы и очистку.')
        if self.noise:
            from restoration import denoise, mix_noise
            if self.filtered is None:
                self.filtered=denoise(image,100,report)
            image=mix_noise(image,self.filtered,self.noise)
        if self.strokes or self.mask is not None:
            report('Ретушь в полном разрешении…')
            image=apply_repairs(image,self.strokes,self.mask,self.method,self.radius,report)[0]
        self.restored=image
        return image

    def repaired(self,report):
        if not self.has_repairs():
            return self.adjusted(report)
        return self.grade(self.restore(report),report,self.after_cache)
