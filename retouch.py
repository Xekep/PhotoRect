"""Optional local biharmonic inpainting for small defects on large scans."""
import sys
from pathlib import Path
from importlib.util import find_spec
import numpy as np
import cv2

EXTRA = Path(__file__).resolve().parent/'.retouch'/sys.implementation.cache_tag.replace('cpython-', 'cp')
if EXTRA.is_dir() and str(EXTRA) not in sys.path:
    # Prefer PhotoRect's existing NumPy / Pillow over copies from the optional install.
    sys.path.append(str(EXTRA))

METHODS = {'Telea':'telea', 'Navier–Stokes':'ns', 'Бигармоника':'biharmonic','LaMa • ИИ':'lama'}
INSTALL_NOTE = ('Запусти install_retouch_windows.bat в папке PhotoRect и перезапусти программу.'
                if sys.platform=='win32' else
                'Установи scikit-image в окружение PhotoRect и перезапусти программу.')


def available():
    return find_spec('skimage') is not None and find_spec('scipy') is not None


def biharmonic(image,mask):
    try:
        from skimage.restoration import inpaint_biharmonic
    except (ImportError,OSError) as exc:
        raise ValueError(INSTALL_NOTE) from exc
    # Only send non-empty regions to the sparse solver. A halo keeps tile
    # boundaries away from the actual output. All tiles read the same original.
    output = image.copy()
    height,width = mask.shape
    tile,halo = 384,24
    for y in range(0,height,tile):
        for x in range(0,width,tile):
            core = mask[y:y+tile,x:x+tile]
            if not cv2.countNonZero(core):
                continue
            left,top,w,h = cv2.boundingRect(core)
            left += x
            top += y
            x0,y0 = max(0,left-halo),max(0,top-halo)
            x1,y1 = min(width,left+w+halo),min(height,top+h+halo)
            missing = mask[y0:y1,x0:x1]>0
            # Bound sparse factorization cost for a broad, solid brush stroke.
            if missing.all() or (missing.sum()>20000 and
                    cv2.distanceTransform(missing.astype(np.uint8),cv2.DIST_L2,3).max()>60):
                raise ValueError('Маска слишком широкая для бигармоники. Выберите Telea или Navier–Stokes.')
            patch = image[y0:y1,x0:x1].astype(np.float32)
            healed = inpaint_biharmonic(patch, missing, channel_axis=-1 if patch.ndim==3 else None)
            section = healed[top-y0:top-y0+h,left-x0:left-x0+w]
            change = mask[top:top+h,left:left+w]>0
            output[top:top+h,left:left+w][change] = np.clip(
                np.rint(section[change]),0,np.iinfo(image.dtype).max)
    return output
