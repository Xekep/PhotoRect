"""Worker-side operations. No access to Tk variables, widgets or the event loop."""
from dataclasses import dataclass
from pathlib import Path
import base64

import cv2
import numpy as np

from photo_core import (adjust_photo, apply_repairs, composite_glare, fit_image,
                        is_valid_curves, is_valid_quad, load_rgb, photo_quad_candidates,
                        rectify)
from border_detector import QuadProposal


def read_source(path, report, project=None):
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
        return source,small,photo_quad_candidates(small,maximum=32)
    h,w=small.shape[:2]
    q=(np.asarray(project['quad_normalized'],np.float64).reshape(4,2)*[w,h]).astype(np.float32)
    if not is_valid_quad(q):
        raise ValueError('Недопустимые координаты углов в проекте.')
    saved=project.get('curves_normalized')
    curves=None if saved is None else (np.asarray(saved,np.float64)*[w,h]).astype(np.float32)
    if curves is not None and not is_valid_curves(q,curves):
        raise ValueError('Недопустимые кривые края в проекте.')
    encoded=project.get('auto_mask_png')
    mask=None
    if encoded:
        report('Чтение маски…')
        raw=np.frombuffer(base64.b64decode(encoded),dtype=np.uint8)
        mask=cv2.imdecode(raw,cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError('Не удалось прочитать автомаску проекта.')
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
        frames.append(QuadProposal(corners,3.,.85,'Фото на скане',edges))
    return source,small,(q,curves,mask,frames,index)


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
    filtered: np.ndarray | None = None

    def geometry(self, report):
        if self.rect is None:
            report('Выравнивание в полном разрешении…')
            self.rect=rectify(self.source,self.quad,self.ratio,curves=self.curves)
        return self.rect

    def adjusted(self, report):
        if self.base is None:
            image=self.geometry(report)
            if self.glare is not None:
                report('Обработка бликов…')
                image=composite_glare(image,*self.glare)
            if self.tone not in ((False,1.,0,0.),(False,1.,0,0.,0.)):
                report('Коррекция света и цвета…')
                image=adjust_photo(image,*self.tone)
            self.base=image
        return self.base

    def repaired(self,report):
        image=self.adjusted(report)
        if self.noise:
            if self.filtered is None:
                from restoration import denoise
                self.filtered=denoise(image,self.noise,report)
            image=self.filtered
        if not self.strokes and self.mask is None:
            return image
        report('Ретушь в полном разрешении…')
        return apply_repairs(image,self.strokes,self.mask,self.method,self.radius,report)[0]
