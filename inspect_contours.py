"""Generate safe contour overlays from any photos. No source image is changed."""
from __future__ import annotations
import argparse
from pathlib import Path
import cv2
import numpy as np
from photo_core import load_rgb,display_rgb,save_lossless,rectify,fit_image
from border_detector import photo_quad_candidates


def inspect(path: Path, output_dir: Path):
    src=fit_image(load_rgb(path),1900)[0]
    proposals=photo_quad_candidates(src,maximum=32)
    if not proposals:
        print(f'Не удалось определить контур: {path}')
        return False
    best=proposals[0]
    overlay=display_rgb(src).copy()
    draw=proposals if best.origin=='Фото на скане' else [best]
    for i,item in enumerate(draw,1):
        path_points=item.curves.reshape(-1,2) if item.curves is not None else item.corners
        poly=np.rint(path_points).astype('int32')
        cv2.polylines(overlay,[poly],True,(0,255,85),max(2,round(max(src.shape[:2])/600)))
        for corner in item.corners:
            cv2.circle(overlay,tuple(np.int32(corner)),6,(255,75,40),-1)
        if len(draw)>1:
            center=tuple(np.int32(item.corners.mean(axis=0)))
            cv2.putText(overlay,str(i),center,cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,0),5)
            cv2.putText(overlay,str(i),center,cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
    output_dir.mkdir(parents=True,exist_ok=True)
    prefix=path.stem
    a=output_dir/f'{prefix}_corners.png'
    b=output_dir/f'{prefix}_rectified.png'
    n=1
    while a.exists() or b.exists():
        n+=1
        a=output_dir/f'{prefix}_{n}_corners.png'
        b=output_dir/f'{prefix}_{n}_rectified.png'
    save_lossless(a,overlay)
    save_lossless(b,rectify(src,best.corners,curves=best.curves))
    print(f'Готово: {path.name}; {best.origin}.')
    print(f'Углы: {np.rint(best.corners).astype(int).tolist()}')
    print(f'Разметка: {a}\nЧерновик: {b}')
    return True


if __name__=='__main__':
    from version import VERSION
    p=argparse.ArgumentParser(description=f'PhotoRect {VERSION}: проверка детектора без ретуши')
    p.add_argument('images',nargs='+',type=Path)
    p.add_argument('--output',type=Path,default=Path('photorect_diagnostics'))
    args=p.parse_args()
    for path in args.images:
        try:inspect(path,args.output)
        except Exception as e:print('Ошибка:',path,e)
