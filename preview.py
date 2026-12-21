"""Responsive slider and zoom previews. Only the Tk thread publishes a finished frame."""
from dataclasses import replace
import queue
import threading

import cv2
import numpy as np

from photo_core import adjust_photo, display_rgb, fit_image, rotate_result


class Preview:
    def __init__(self,app):
        self.app=app
        self.ticket=0
        self.provisional=False
        self.timer=self.quick=self.thread=None

    def cancel(self,keep_quick=False):
        self.ticket+=1
        for timer in (self.timer,None if keep_quick else self.quick):
            if timer is not None:self.app.root.after_cancel(timer)
        self.timer=None
        if not keep_quick:self.quick=None

    def drag(self):
        if self.quick is None:
            self.quick=self.app.root.after(35,self._small)

    def _small(self):
        self.quick=None
        a=self.app
        if a.worker_busy or a.corrected_preview is None or a.painting or a._is_before():return
        if a.zoom_var.get()!='Вписать':
            # Keep the real viewport and cursor mapping even during a drag.
            if a.full_rect is not None and self.can_crop(a.show_repair_var.get()):
                a._draw_right()
            return
        if a.show_mask_var.get() and (a.strokes or a.auto_mask_enabled):return
        src=a.corrected_preview
        if a.show_repair_var.get():
            if a._preview_input is not None:src=a._preview_input
            elif a._stages is not None and a._stages.restored is not None:
                if a._plan().restored is None:return
                a._preview_input=cv2.resize(a._stages.restored,src.shape[1::-1],interpolation=cv2.INTER_AREA)
                src=a._preview_input
        sample=fit_image(src,560)[0]
        img=adjust_photo(sample,*a._tone())
        img=rotate_result(display_rgb(img),a.rotate_count)
        if a.compare:
            before=sample if a._compare_original() else adjust_photo(fit_image(a.corrected_preview,560)[0],*a._tone())
            split=round(img.shape[1]*a.divider)
            img=img.copy()
            before=rotate_result(display_rgb(before),a.rotate_count)
            if before.shape!=img.shape:before=cv2.resize(before,img.shape[1::-1])
            img[:,:split]=before[:,:split]
        a.right_canvas.delete('all')
        a._fit_canvas(a.right_canvas,img,'right')

    def can_crop(self,repaired):
        a=self.app
        if a.full_rect is None or a._stages is None:return False
        plan=a._plan()
        if plan.glare is not None and (not repaired or a.compare and not a._compare_original()):
            return False
        return not repaired or not plan.has_repairs() or plan.restored is not None

    def crop(self,region,repaired):
        a=self.app
        full=a.full_repaired if repaired else a.full_base
        if full is not None:return full[region]
        plan=a._plan()
        after=repaired and plan.has_repairs()
        src=plan.restored if after else plan.rect
        cache=plan.after_cache if after else plan.before_cache
        pixels=adjust_photo(src,*plan.tone,cache=cache,region=region)
        self.schedule()
        if pixels is not None:return pixels
        # Local lighting depends on the whole image. Use a provisional crop
        # with those global statistics, then replace it with the native one.
        self.provisional=True
        proxy=a.corrected_preview
        if after:
            if a._preview_input is None or a._preview_input.shape[:2]!=proxy.shape[:2]:
                a._preview_input=cv2.resize(src,proxy.shape[1::-1],interpolation=cv2.INTER_AREA)
            proxy=a._preview_input
        proxy=adjust_photo(proxy,*plan.tone,cache=a._fit_after if after else a._fit_before)
        y,x=region
        sy,sx=proxy.shape[0]/src.shape[0],proxy.shape[1]/src.shape[1]
        matrix=np.float32([[sx,0,(x.start+.5)*sx-.5],[0,sy,(y.start+.5)*sy-.5]])
        return cv2.warpAffine(proxy,matrix,(x.stop-x.start,y.stop-y.start),
                              flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)

    def schedule(self):
        if self.timer is None:
            delay=1000 if self.app.zoom_var.get()=='Вписать' else 350
            self.timer=self.app.root.after(delay,self._start)

    def _start(self):
        a=self.app
        self.timer=None
        if a.worker_busy or a.src_full is None or a.painting or a.side_editor or a._is_before():return
        if self.thread is not None:
            self.timer=a.root.after(80,self._start)
            return
        after=a.show_repair_var.get()
        before=not after or (a.compare and not a._compare_original())
        if (not after or a.full_repaired is not None) and (not before or a.full_base is not None):return
        plan=a._plan()
        if after and plan.has_repairs() and plan.restored is None:return
        if a.zoom_var.get()=='Вписать':
            w,h=a._full_size()
            if w*h>32_000_000 or (plan.rect is None and not any(plan.tone[2:]) and not plan.tone[0] and plan.tone[1]==1):return
        ticket=self.ticket
        done=queue.SimpleQueue()
        def work():
            try:
                if before:plan.adjusted(lambda _:None)
                result=plan.repaired(lambda _:None) if after else None
                done.put((result,None))
            except Exception as exc:
                done.put((None,str(exc)))
        def poll():
            if done.empty():
                a.root.after(45,poll)
                return
            self.thread=None
            result,error=done.get()
            if ticket!=self.ticket or a.worker_busy:return
            if error:
                a.status_var.set('Ошибка фоновой коррекции • '+error)
                return
            a.full_rect,a.full_base=plan.rect,plan.base
            a._stages=replace(plan,base=None)
            if after:a.full_repaired=result
            if a.zoom_var.get()!='Вписать':a._draw_right()
        self.thread=threading.Thread(target=work,name="PhotoRect preview",daemon=False)
        self.thread.start()
        a.root.after(45,poll)
