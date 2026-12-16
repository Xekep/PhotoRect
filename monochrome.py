"""Monochrome profiles and a hue-based mixer for RGB scans, in 8 or 16 bits."""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np


# Stable keys used by projects. The order also defines the contact sheet.
COLOR_MODES = {
    'color': 'Исходный цвет', 'scan': 'Для сканов', 'neutral': 'Классика',
    'portrait': 'Портрет', 'landscape': 'Пейзаж', 'contrast': 'Контраст',
    'matte': 'Матовый', 'film': 'Плёнка', 'bright': 'Светлый',
}

# Input hue in degrees; the mixer wraps around red at 360 degrees.
BANDS = (
    ('Красные', 0, '#df5147'), ('Оранжевые', 30, '#ec8736'),
    ('Жёлтые', 60, '#dbb523'), ('Зелёные', 120, '#4aaf62'),
    ('Голубые', 180, '#21adba'), ('Синие', 240, '#4485eb'),
    ('Фиолетовые', 270, '#925ddc'), ('Пурпурные', 315, '#d451a1'),
)
ZERO = (0,)*len(BANDS)
# Tone-curve control points and contributions of the eight hue bands.
INPUT = (0, 32, 64, 96, 128, 160, 192, 224, 255)
PROFILES = {
    'portrait':  ((6, 37, 76, 114, 148, 178, 204, 228, 250), (14, 34, 10, -5, -7, -14, 0, 5)),
    'landscape': ((0, 20, 49, 85, 129, 172, 210, 237, 255), (8, 8, 23, 22, -31, -60, -20, 0)),
    'contrast':  ((0, 10, 34, 72, 125, 181, 223, 247, 255), ZERO),
    'matte':     ((28, 48, 69, 98, 130, 162, 191, 216, 237), ZERO),
    'film':      ((10, 25, 51, 90, 135, 178, 208, 230, 246), (-8, 12, 18, 5, -15, -32, -12, -9)),
    'bright':    ((3, 55, 104, 145, 178, 204, 225, 242, 255), (8, 12, 5, 0, 0, 0, 0, 0)),
}


@dataclass(frozen=True)
class MonoSettings:
    mode: str
    strength: int = 100
    mix: tuple = ZERO

    def __post_init__(self):
        if not isinstance(self.mode, str) or self.mode not in COLOR_MODES:
            raise ValueError('Неизвестный фильтр ЧБ.')
        if (type(self.strength) is not int or not 0 <= self.strength <= 100
                or not isinstance(self.mix, tuple) or len(self.mix) != len(BANDS)
                or any(type(x) is not int or not -100 <= x <= 100 for x in self.mix)):
            raise ValueError('Некорректные настройки микшера ЧБ.')

    @classmethod
    def from_project(cls, data):
        # The old checkbox used OpenCV's standard grayscale conversion.
        mode = data.get('color_mode', 'neutral' if data.get('gray', True) else 'color')
        mix = data.get('bw_mix', list(ZERO))
        if not isinstance(mix, list):
            raise ValueError('Некорректный микшер ЧБ.')
        return cls(mode, data.get('bw_strength', 100), tuple(mix))


@lru_cache(maxsize=24)
def _curve(mode, strength, limit):
    x = np.arange(limit+1, dtype=np.float64)
    full = np.interp(x*(255./limit), INPUT, PROFILES[mode][0])*(limit/255.)
    return np.rint(x+(full-x)*(strength/100.)).astype(np.uint16 if limit>255 else np.uint8)


def _hue_lut(bands):
    # Smooth interpolation across hue boundaries including magenta to red.
    knots = np.array([b[1] for b in BANDS]+[360])
    hue = np.arange(3601)/10.
    i = np.searchsorted(knots[1:], hue, side='left')
    t = (hue-knots[i])/(knots[i+1]-knots[i])
    t = t*t*(3-2*t)
    values = np.r_[bands, bands[0]]
    return (values[i]*(1-t)+values[i+1]*t).astype(np.float32)


def convert_color(image, settings):
    """Apply a preset without modifying the original. Color is never mixed back in."""
    if isinstance(settings, str):
        settings = MonoSettings(settings)
    mode = settings.mode
    if mode == 'color':
        return image
    rgb = image.ndim == 3
    limit = np.iinfo(image.dtype).max
    strength = settings.strength
    curve = _curve(mode, strength, limit) if mode in PROFILES and strength else None
    weights = np.asarray(settings.mix) + np.asarray(PROFILES.get(mode, (None,ZERO))[1])*(strength/100.)
    lut = _hue_lut(weights) if rgb and weights.any() else None
    if not rgb and curve is None:
        return image
    gray = np.empty(image.shape[:2], image.dtype)
    for y in range(0,len(image),128):
        tile = image[y:y+128]
        lum = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) if rgb else tile
        if rgb and mode == 'scan' and strength:
            # Per-pixel channel median rejects one anomalous channel without
            # averaging neighbouring pixels or blurring the grain of the print.
            r,g,b = cv2.split(tile)
            median = cv2.min(cv2.max(r,g), cv2.max(cv2.min(r,g),b))
            lum = median if strength==100 else cv2.addWeighted(lum,1-strength/100.,median,strength/100.,0)
        if lut is not None:
            hsv = cv2.cvtColor(tile.astype(np.float32)/limit,cv2.COLOR_RGB2HSV)
            hue = np.rint(hsv[...,0]*10).astype(np.int32)
            # Chroma weighting protects neutral areas and avoids a hue jump in shadows.
            change = lut[hue] * hsv[...,1] * hsv[...,2] * (.006*limit)
            lum = np.rint(np.clip(lum+change,0,limit)).astype(image.dtype)
        gray[y:y+128] = curve[lum] if curve is not None else lum
    return gray
