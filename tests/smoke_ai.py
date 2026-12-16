"""Optional end-to-end test. Requires the local PhotoRect AI pack."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import ai_pack
import photo_core as pc
import studio_ui
from photo_cleaner import PhotoRectApp
from photo_core import load_rgb,save_lossless,draw_strokes


def smoke():
    assert ai_pack.ready(), ai_pack.INSTALL_NOTE
    errors=[]
    messagebox.showerror=lambda *a,**kw:errors.append(a)
    ui_temp=TemporaryDirectory()
    studio_ui.PREFERENCE=Path(ui_temp.name)/'theme.txt'
    import recovery
    recovery.drafts=lambda:studio_ui.PREFERENCE.parent/'drafts'
    root=tk.Tk()
    root.geometry('1000x690')
    app=PhotoRectApp(root)
    def wait():
        deadline=time.monotonic()+120
        while app.worker_busy:
            root.update()
            assert time.monotonic()<deadline
            time.sleep(.02)
        root.update()
        assert not errors,errors
    def event(u,v,state=0):
        x0,y0,z,_,_,w,h=app.right_mapping
        return SimpleNamespace(x=round(x0+u*w*z),y=round(y0+v*h*z),num=1,state=state)
    with TemporaryDirectory() as directory:
        src=Path(directory)/'скан.png'
        out=Path(directory)/'выход.png'
        pixels=np.full((300,460,3),130,np.uint8)
        cv2.circle(pixels,(220,155),14,(25,25,25),-1)
        cv2.line(pixels,(30,30),(380,65),(255,255,255),2)
        save_lossless(src,pixels)
        root.update()
        app.load_photo(str(src))
        wait()
        app.use_full_frame()
        wait()
        app.smart_remove()
        app._paint_start(event(.40,.4))
        for pos in [(.57,.4),(.57,.61),(.40,.61)]:
            app._paint_move(event(*pos))
        app._paint_finish(event(.40,.4))
        assert app.strokes[-1]['kind']=='lasso'
        app.view_repair('compare')
        wait()
        app._paint_start(event(.25,.4))
        app._paint_move(event(.7,.4))
        app._paint_finish(event(.7,.4))
        assert len(app.strokes)==1 and abs(app.divider-.7)<.02
        mask,_=draw_strokes(app.full_base.shape[:2],app.strokes)
        result=app.full_repaired
        assert np.array_equal(result[mask==0],app.full_base[mask==0])
        assert result[155,220,0]>88
        app.view_repair('after')
        with patch.object(ai_pack,'infer',wraps=ai_pack.infer) as infer:
            app.tabs['ЧБ'].invoke()
            app.look_buttons['portrait'].invoke()
            wait()
            app.view_repair('compare')
            wait()
            np.testing.assert_array_equal(app._before_tone(True),result)
            np.testing.assert_array_equal(app._before_tone(False),result)
            np.testing.assert_array_equal(app._plan(True).repaired(lambda _:None),
                                          pc.adjust_photo(result,*app._tone()))
            app.undo()
            wait()
            app.tabs['Ретушь'].invoke()
            assert app.strokes and not infer.called
        filedialog.asksaveasfilename=lambda **kw:str(out)
        app.format_var.set(studio_ui.FORMATS['png'][0])
        app.save_image()
        wait()
        assert np.array_equal(load_rgb(out),result)
        app.undo()
        wait()
        assert not app.strokes
        app.tool_var.set('Лечение')
        app._paint_start(event(.25,.65,1))
        app._paint_start(event(.47,.55))
        app._paint_finish(event(.47,.55))
        wait()
        assert app.strokes[-1]['kind']=='heal'
        app.undo()
        wait()
        app.auto_scratch()
        wait()
        assert app.auto_mask_full.any()
        draft=app.auto_mask_full
        app.tabs['ЧБ'].invoke()
        app.look_buttons['film'].invoke()
        wait()
        assert app.auto_mask_full is draft and app._plan(export=True).mask is None
        app.undo()
        wait()
        app.tabs['Очистка'].invoke()
        assert app.auto_mask_full is draft
        assert app._plan(export=True).mask is None
        app.apply_defects.invoke()
        app.cancel_job.set()
        wait()
        assert not app.approve_auto_var.get()
        app.view_repair('after')
        wait()
        cached=app.full_repaired
        assert cached is not None and not app.approve_auto_var.get()
        app.apply_defects.invoke()
        assert not app.worker_busy and app.full_repaired is cached
        assert app.approve_auto_var.get()
        app.clear_auto()
        app.apply_noise()
        app.cancel_job.set()
        wait()
        assert not app.noise_level
        app.apply_noise()
        wait()
        assert app.filtered is not None
        assert app.noise_level==35
        app.noise_var.set(60)
        assert '35%' in app.noise_note.cget('text') and app._plan(export=True).noise==35
        prediction=app.filtered
        worker=ai_pack.worker.proc
        repeated=ai_pack.infer('noise',app.full_rect,lambda _:None)
        np.testing.assert_array_equal(repeated,prediction)
        assert ai_pack.worker.proc is worker
        app.apply_noise()
        wait()
        assert app.noise_level==60 and app.filtered is prediction
        for mode in ('before','mask','compare','after'):
            app.view_repair(mode)
            wait()
            assert app.filtered is prediction
        app.noise_reset.invoke()
        wait()
        assert app.noise_level==0 and app.noise_reset.instate(['disabled'])
        app.tabs['ЧБ'].invoke()
        app.look_buttons['film'].invoke()
        wait()
        app.apply_noise()
        wait()
        assert app.filtered is prediction
        assert app.filtered.ndim==3 and app.full_repaired.ndim==2
        app.save_image()
        wait()
        assert load_rgb(out).ndim==2
        assert np.array_equal(load_rgb(src),pixels)
        print('AI GUI OK • lasso, LaMa, split, export, healing, mask, cancel, SCUNet')
    ai_pack.worker.close()
    assert worker.poll() is not None
    root.destroy()
    ui_temp.cleanup()


if __name__=='__main__':
    smoke()
