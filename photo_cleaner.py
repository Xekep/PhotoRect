"""PhotoRect GUI: archival photo rectification with user-approved repairs."""
from __future__ import annotations

import copy
import shutil
import sys
import app_paths
from dataclasses import replace
import os
from pathlib import Path
import threading
import queue
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from urllib.parse import unquote, urlparse

import cv2
import numpy as np
from PIL import Image, ImageTk

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    DND_FILES = TkinterDnD = None

from photo_core import (
    adjust_photo, apply_repairs, photo_quad_candidates, order_quad, display_rgb,
    draw_strokes, draw_strokes_crop, find_glare_replacements, fit_image, is_valid_quad,
    load_project, load_rgb, rectify, save_project,
    straight_curves, is_valid_curves,
)

from version import VERSION
import studio_ui
from preview import Preview
from photo_core import ToneCache
from review_ui import FolderController
import retouch
import ai_pack
import restoration
import light_tools
from monochrome import BANDS, COLOR_MODES, MonoSettings
from studio_ui import RED, ACCENT
from photo_jobs import (RATIOS, RenderPlan, aspect_ratio, encode_masks, finish_options,
                        read_source, render_frame)
from border_detector import QuadProposal
from scan_edges import review_print
from edge_review import SideEditor
from angle_hint import draw_angle, loupe_position
from photo_core import (
    FORMATS, encode_image, export_image, save_encoded, output_size, rotate_result,
    rotate_point, result_viewport, zoom_anchor, zoom_viewport,
)


class PhotoRectApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(f'PhotoRect {VERSION} • бережная оцифровка фотографий')
        icon = Path(__file__).with_name('PhotoRect.ico')
        if os.name=='nt' and icon.is_file():
            root.iconbitmap(default=str(icon))
        root.geometry(f'{min(root.winfo_screenwidth()-40,1420)}x{min(root.winfo_screenheight()-95,900)}')
        root.minsize(1000, 690)
        self.palette=studio_ui.initial_palette()
        studio_ui.style(root,self.palette)
        self.source_path: str | None = None
        self.project_path: str | None = None
        self.src_full = None
        self.src_work = None
        self.quad = None  # WORK coordinates
        self.curves = None  # Four edge paths in WORK coordinates
        self.border_candidates = []
        self.scan_edits = {}
        self.side_editor = None
        self.edge_cycles = {}
        self.candidate_index = 0
        self.manual_active = False
        self.manual_points = []
        self.corrected_preview = None
        self._preview_limit = None
        self.working_preview = None
        self.full_rect = None
        self.full_base = None
        self.full_repaired = self.preview_repaired = None
        self.auto_mask_full = None
        self.auto_mask_enabled = False
        self.strokes: list[dict] = []
        self.undo_stack: list[dict] = []
        self.result_turns = {}
        self.legacy_rotation = 0
        self.glare_enabled = False
        self.glare_second_path = None
        self.glare_aligned = None
        self.glare_mask = None
        self.glare_quality = None
        self.worker_busy = False
        self.left_image = self.right_image = self.loupe_image = None
        self.left_mapping = self.right_mapping = None
        self.active_corner = None
        self.active_curve = None
        self.painting = False
        self.paint_kind = 'paint'
        self.paint_last = None
        self.clone_anchor = None
        self.preview_job = self.render_job = None
        self.pan_start = None
        self.pan_center_start = None
        self.zoom_center = [.5,.5]

        self.curve_var = tk.BooleanVar(value=False)
        self.ratio_var = tk.StringVar(value='По контуру')
        self.custom_w = tk.StringVar(value='10')
        self.custom_h = tk.StringVar(value='15')
        self.color_mode = 'color'
        self.color_label = tk.StringVar(value=COLOR_MODES[self.color_mode])
        self.bw_strength = tk.IntVar(value=100)
        self.bw_mix = [tk.IntVar(value=0) for _ in BANDS]
        self.contrast_var = tk.IntVar(value=100)
        self.brightness_var = tk.IntVar(value=0)
        self.illumination_var = tk.IntVar(value=0)
        self.fade_var = tk.IntVar(value=0)
        self.light_vars = {key:tk.IntVar(value=0) for key in light_tools.CONTROLS}
        self.light_strokes = []
        self.grade={}
        self.variant='A'
        self.variants={}
        self.adding_frame=False
        self.redo_stack=[]
        self.light_brush = tk.BooleanVar(value=False)
        self.light_radius = tk.IntVar(value=8)
        self.light_amount = tk.IntVar(value=-20)
        self.light_detail = tk.IntVar(value=45)
        self.face_levels = []
        self.scan_strength = tk.IntVar(value=0)
        self.face_strength = tk.IntVar(value=0)
        self.colorize_var = tk.BooleanVar(value=False)
        self.upscale_var = tk.BooleanVar(value=False)
        self.zoom_var = tk.StringVar(value='Вписать')
        self.tool_var = tk.StringVar(value='Кисть')
        self.feather_var = tk.IntVar(value=35)
        self.lines_var = tk.BooleanVar(value=True)
        self.dust_var = tk.BooleanVar(value=True)
        self.ai_lines_var = tk.BooleanVar(value=ai_pack.ready())
        self.protect_var = tk.StringVar(value='Глаза и рот' if ai_pack.ready() else 'Выкл.')
        self.noise_var = tk.IntVar(value=35)
        self.noise_level = 0
        self._stages = None
        self._preview_input = None
        self._fit_before,self._fit_after=ToneCache(),ToneCache()
        self.preview=Preview(self)
        self.expanded = False
        self.compare = False
        self.divider = .5
        self.sliding = False
        self.cancel_job = threading.Event()
        self.brush_size = tk.IntVar(value=8)
        self.sensitivity_var = tk.IntVar(value=50)
        self.method_var = tk.StringVar(value='Telea')
        self.radius_var = tk.DoubleVar(value=2.2)
        self.show_mask_var = tk.BooleanVar(value=True)
        self.show_repair_var = tk.BooleanVar(value=False)
        self.approve_auto_var = tk.BooleanVar(value=False)
        self.glare_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value='Открыть фото   Ctrl+O       Экспорт   Ctrl+S       Отменить   Ctrl+Z')

        self.folder=None
        self._build()
        self.folder=FolderController(self)
        from recovery import Recovery
        self.recovery=Recovery(self)
        self._set_color_mode('color')
        self.noise_var.trace_add('write',lambda *_:self._sync_noise_ui())
        for var in (self.contrast_var,self.brightness_var,self.illumination_var,self.fade_var,
                    self.scan_strength,self.face_strength,self.colorize_var,self.upscale_var,self.bw_strength,
                    *self.light_vars.values(),*self.bw_mix):
            var.trace_add('write',self._sync_panel)
        self._sync_repair_ui()
        self._packed_export=None
        self._pref_job=None
        self._setting_format=False
        self._configure_formats()
        for var in (self.radius_var,self.custom_w,self.custom_h):
            var.trace_add('write',lambda *_:self._clear_size())
        self.format_var.trace_add('write',self._format_hint)
        self.quality_var.trace_add('write',self._quality_changed)
        self._enable_drop()
        root.bind('<F6>',lambda e:self.toggle_result())
        root.bind('<Control-o>',lambda e:self.open_dialog())
        root.bind('<Control-s>',lambda e:self.save_image())
        root.bind('<Control-Shift-S>',lambda e:self.save_project_dialog())
        root.bind('<Control-z>',lambda e:self.undo())
        if sys.platform=='darwin':
            root.bind('<Command-o>',lambda e:self.open_dialog())
            root.bind('<Command-s>',lambda e:self.save_image())
            root.bind('<Command-Shift-S>',lambda e:self.save_project_dialog())
            root.bind('<Command-z>',lambda e:self.undo())
        root.bind('<Escape>',lambda e:self.cancel_mode())
        root.bind('<Control-y>',lambda e:self.redo())
        root.bind('<Control-Shift-Z>',lambda e:self.redo())
        if sys.platform=='darwin':root.bind('<Command-Shift-Z>',lambda e:self.redo())
        root.bind('<Return>',self.folder.enter)
        root.after(150,self._draw_both)

    def _build(self):
        studio_ui.build(self,RATIOS)
        self.left_canvas.bind('<Configure>',lambda e:self._schedule_render())
        self.right_canvas.bind('<Configure>',lambda e:self._schedule_render())
        self.left_canvas.bind('<ButtonPress-1>',self._corner_start)
        self.left_canvas.bind('<B1-Motion>',self._corner_drag)
        self.left_canvas.bind('<ButtonRelease-1>',self._corner_finish)
        self.left_canvas.bind('<Motion>',self._left_hover)
        self.left_canvas.bind('<Button-2>' if sys.platform=='darwin' else '<Button-3>',lambda e:self.side_action('back'))
        self.left_canvas.bind('<Leave>',lambda e:self.left_canvas.delete('loupe'))
        self.right_canvas.bind('<Motion>',self._brush_cursor)
        self.right_canvas.bind('<Leave>',lambda e:self.right_canvas.delete('brush'))
        self.right_canvas.bind('<Option-ButtonPress-1>' if sys.platform=='darwin' else '<Alt-ButtonPress-1>',self._set_source)
        self.right_canvas.bind('<ButtonPress-1>',self._paint_start)
        self.right_canvas.bind('<B1-Motion>',self._paint_move)
        self.right_canvas.bind('<ButtonRelease-1>',self._paint_finish)
        right,middle=(2,3) if sys.platform=='darwin' else (3,2)
        self.right_canvas.bind(f'<ButtonPress-{right}>',self._paint_start)
        self.right_canvas.bind(f'<B{right}-Motion>',self._paint_move)
        self.right_canvas.bind(f'<ButtonRelease-{right}>',self._paint_finish)
        self.right_canvas.bind(f'<ButtonPress-{middle}>',self._pan_begin)
        self.right_canvas.bind(f'<B{middle}-Motion>',self._pan_drag)
        self.right_canvas.bind('<MouseWheel>',self._wheel_zoom)
        if sys.platform!='darwin':
            self.right_canvas.bind('<Button-4>',lambda e:self._wheel_zoom(e,1))
            self.right_canvas.bind('<Button-5>',lambda e:self._wheel_zoom(e,-1))

        self.root.protocol('WM_DELETE_WINDOW',self._close)

    def _close(self):
        if self.worker_busy:
            self.status_var.set('Дождись завершения операции перед закрытием.')
            return
        self.folder.flush_then(self._close_saved)

    def _close_saved(self):
        self.preview.cancel()
        ai_pack.worker.close()
        self.folder.detach()
        self.recovery.shutdown()
        if self._pref_job is not None:
            self.root.after_cancel(self._pref_job)
            self._persist_format()
        self.root.destroy()

    def _run(self, title, work, finish, cancellable=False):
        """Serialize jobs. Only the UI poller touches Tk or commits results."""
        if self.worker_busy:return
        self.preview.cancel()
        self.worker_busy=True
        self.cancel_job.clear()
        if cancellable:self.stop_button.pack(side='right',padx=6)
        started=time.monotonic()
        messages=queue.SimpleQueue()
        self.status_label.configure(foreground=self.palette.blue)
        self.status_var.set(title+'…')
        self.progress.pack(side='right',padx=(8,0))
        self.elapsed.pack(side='right')
        self.progress.start(12)
        self.root.focus_set()
        self.root.tk.call('tk','busy','hold',self.content,'-cursor','watch')

        def worker():
            try:
                def report(text):
                    if self.cancel_job.is_set():raise ai_pack.Cancelled()
                    messages.put(('stage',text))
                result=work(report)
            except ai_pack.Cancelled:
                messages.put(('cancel',None))
            except Exception as exc:
                messages.put(('error',str(exc) or type(exc).__name__))
            else:
                messages.put(('done',result))

        def poll():
            self.elapsed.configure(text=f'{time.monotonic()-started:.1f} с')
            while not messages.empty():
                kind,value=messages.get()
                if kind=='stage':
                    self.status_var.set(value)
                    continue
                self.worker_busy=False
                self.stop_button.pack_forget()
                self.progress.stop()
                self.progress.pack_forget()
                self.elapsed.pack_forget()
                self.root.tk.call('tk','busy','forget',self.content)
                self.status_label.configure(foreground=self.palette.muted)
                self.status_var.set('Готово')
                try:
                    if kind in ('error','cancel'):
                        if cancellable:
                            self.compare=False
                            self.show_repair_var.set(False)
                            self.show_mask_var.set(True)
                            self._draw_right()
                        if kind=='cancel':
                            self.status_var.set('Операция отменена.')
                            return
                        raise ValueError(value)
                    finish(value)
                    if self.preview.provisional and not self.worker_busy:self._draw_right()
                except Exception as exc:
                    self.status_var.set('Операция не завершена.')
                    messagebox.showerror(title,str(exc),parent=self.root)
                return
            self.root.after(35,poll)
        threading.Thread(target=worker,daemon=True).start()
        self.root.after(30,poll)

    def _light_data(self):
        data={k:v.get() for k,v in self.light_vars.items() if v.get()}
        if self.grade:data['grade']=copy.deepcopy(self.grade)
        if self.light_strokes:data['brush']=copy.deepcopy(self.light_strokes)
        return data

    def _load_light(self,data):
        for k,var in self.light_vars.items():var.set(data.get(k,0))
        self.light_strokes=copy.deepcopy(data.get('brush',[]))
        self.grade=copy.deepcopy(data.get('grade',{}))
        self.grading.cancel()
        self.grading.sync()

    def _mono_settings(self):
        return MonoSettings(self.color_mode,self.bw_strength.get(),tuple(v.get() for v in self.bw_mix))

    def _load_mono(self,settings):
        self.bw_strength.set(settings.strength)
        for var,value in zip(self.bw_mix,settings.mix):var.set(value)
        self._set_color_mode(settings.mode)

    def _tone(self):
        bw=self._mono_settings() if self.color_mode!='color' else False
        tone=(bw,self.contrast_var.get()/100,self.brightness_var.get(),
              self.illumination_var.get()/100,self.fade_var.get()/100)
        light=self._light_data()
        return (*tone,light) if light else tone

    def _plan(self,export=False):
        mask=self.auto_mask_full if self.auto_mask_enabled else None
        if export and not self.approve_auto_var.get():mask=None
        glare=(self.glare_aligned,self.glare_mask) if self.glare_enabled else None
        tone=self._tone()
        plan=RenderPlan(self.src_full,self._full_quad(),self._full_curves(),self._ratio(),
                          tone,glare,copy.deepcopy(self.strokes),mask,
                          retouch.METHODS[self.method_var.get()],self.radius_var.get(),
                          self.full_rect,self.full_base,self.noise_level)
        plan.reuse(self._stages)
        return plan

    @property
    def filtered(self):
        return self._stages.filtered if self._stages is not None else None

    def _commit_render(self,plan,result):
        # Keep just one frame. No cached image is attached to an undo/project record.
        self.preview.cancel()
        self.full_rect,self.full_base=plan.rect,plan.base
        self._stages=replace(plan,base=None)
        self._preview_input=None
        self.full_repaired=result
        self.preview_repaired=None

    def _cache_export(self,plan):
        # A draft mask may be visible but must never leak into a saved photo.
        if plan.filtered is not None or plan.restored is not None:
            self.full_rect=plan.rect
            if self.auto_mask_enabled and not self.approve_auto_var.get() and self._stages is not None:
                self._stages.filtered=plan.filtered
            else:
                self._stages=replace(plan,base=None)
                self._preview_input=None

    def _prepare_zoom(self,repaired,anchor=None):
        if self.worker_busy:return
        plan=self._plan()
        if self._is_before():
            def ready(rect):
                self.full_rect=rect
                self._draw_right(anchor)
            self._run('Увеличение',plan.geometry,ready)
            return
        need_before=not repaired or (self.compare and not self._compare_original())
        cached=self.full_repaired if repaired else None
        def work(report):
            if need_before:plan.adjusted(report)
            if cached is not None:return cached
            return plan.repaired(report) if repaired else plan.base
        def finish(result):
            if repaired:
                self._commit_render(plan,result)
            else:
                self.full_rect,self.full_base=plan.rect,plan.base
                self._stages=replace(plan,base=None)
            self._draw_right(anchor)
        self._run('Реставрация' if repaired else 'Увеличение',work,finish,repaired)

    def _enable_drop(self):
        if DND_FILES is None or not hasattr(self.root,'drop_target_register'):
            self.status_var.set('Открой фото кнопкой или нажми Ctrl+O.')
            return
        for w in (self.root,self.left_canvas,self.right_canvas,self.welcome):
            w.drop_target_register(DND_FILES)
            w.dnd_bind('<<Drop>>',self._dropped)

    def _dropped(self,event):
        if self.worker_busy:return
        try:
            paths=self.root.tk.splitlist(event.data)
            if not paths:return
            path=paths[0]
            if path.startswith('file:'):
                path=unquote(urlparse(path).path)
                if os.name=='nt' and path.startswith('/') and len(path)>2 and path[2]==':':path=path[1:]
            if path.lower().endswith('.photorect.json'):
                self.load_project_file(path)
            else:
                self.load_photo(path)
        except Exception as exc:
            messagebox.showerror('Drag-and-drop',str(exc),parent=self.root)

    def open_dialog(self):
        if self.worker_busy:return
        path=filedialog.askopenfilename(parent=self.root,title='Открыть фото',
            filetypes=[('Изображения','*.png *.jpg *.jpeg *.tif *.tiff *.webp *.bmp'),('Все файлы','*.*')])
        if path:self.load_photo(path)

    def load_photo(self,path):
        if self.worker_busy:return
        self.folder.flush_then(lambda:self._open_image(path))

    def _open_image(self,path):
        def finish(result):
            src,small,(candidates,turns)=result
            self.folder.detach()
            self._install_source(path,src,small)
            note=self._detect_corners(candidates)
            self.result_turns=turns
            self.recovery.reset()
            aligned=sum(item.original is not None for item in candidates)
            if turns:note+=f' Поворот по лицам • {len(turns)}.'
            if aligned:note+=f' По прямому углу • {aligned}.'
            self._recompute_preview()
            self.status_var.set(note)
        self._run('Открытие фото',lambda report:read_source(path,report),finish)

    def _install_source(self,path,src,small):
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job=None
        if self.side_editor:self.side_editor.leave()
        self.edge_cycles={}
        self._left_key=None
        if self.expanded:self.toggle_result()
        self.src_full=src
        self._configure_formats()
        self.src_work=small
        self.source_path=str(Path(path).resolve())
        self.result_turns={}
        self.legacy_rotation=0
        self.undo_stack=[]
        self.redo_stack=[]
        self.adding_frame=False
        self.border_candidates=[]
        self._sync_actions()
        self.scan_edits={}
        self.project_path=self.clone_anchor=None
        self.active_corner=self.active_curve=None
        self.painting=False
        self.zoom_var.set('Вписать')
        self.zoom_center=[.5,.5]
        self.working_preview=self.corrected_preview=None
        self._apply_edits({})

    def _full_size(self):
        q=self._full_quad()
        h,w=self.src_full.shape[:2]
        if self.curves is None and self._ratio() is None and np.allclose(
                q,[[0,0],[w-1,0],[w-1,h-1],[0,h-1]],rtol=0,atol=.005):
            return w,h
        return output_size(q,self._ratio())

    def _ratio(self):
        return aspect_ratio(self.ratio_var.get(),self.custom_w.get(),self.custom_h.get())

    def _full_quad(self):
        ph,pw=self.src_work.shape[:2];h,w=self.src_full.shape[:2]
        factor=np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])
        return self.quad*factor

    def _full_curves(self):
        if self.curves is None:
            return None
        ph,pw=self.src_work.shape[:2];h,w=self.src_full.shape[:2]
        return self.curves*np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])

    def _edits(self):
        """Detached controls and strokes. Large read-only masks are shared with undo."""
        return dict(ratio=self.ratio_var.get(),custom_w=self.custom_w.get(),custom_h=self.custom_h.get(),
                    gray=self.color_mode!='color',color_mode=self.color_mode,
                    bw_strength=self.bw_strength.get(),bw_mix=[v.get() for v in self.bw_mix],
                    contrast=self.contrast_var.get(),brightness=self.brightness_var.get(),
                    illumination=self.illumination_var.get(),fade=self.fade_var.get(),
                    light=self._light_data(),variant=self.variant,variants=copy.deepcopy(self.variants),face_levels=copy.deepcopy(self.face_levels),
                    scan_strength=self.scan_strength.get(),face_strength=self.face_strength.get(),
                    colorize=self.colorize_var.get(),
                    upscale=self.upscale_var.get(),auto=self.auto_mask_enabled,
                    auto_approved=self.approve_auto_var.get(),sensitivity=self.sensitivity_var.get(),
                    lines=self.lines_var.get(),dust=self.dust_var.get(),ai_lines=self.ai_lines_var.get(),
                    protect=self.protect_var.get(),noise=self.noise_level,noise_slider=self.noise_var.get(),
                    method=self.method_var.get(),inpaint_radius=self.radius_var.get(),
                    strokes=copy.deepcopy(self.strokes),show_repair=self.show_repair_var.get(),
                    show_mask=self.show_mask_var.get(),glare_enabled=self.glare_enabled,
                    glare_source=self.glare_second_path if self.glare_aligned is not None else None,
                    _glare=(self.glare_aligned,self.glare_mask) if self.glare_aligned is not None else None,
                    _mask=self.auto_mask_full if self.auto_mask_enabled else None)

    def _load_tone(self,data):
        self._load_mono(MonoSettings.from_project(data) if data else MonoSettings('color'))
        self.contrast_var.set(data.get('contrast',100))
        self.brightness_var.set(data.get('brightness',0))
        self.illumination_var.set(data.get('illumination',0))
        self.fade_var.set(data.get('fade',0))
        self.variant=data.get('variant','A')
        self.variants=copy.deepcopy(data.get('variants',{}))
        self._load_light(data.get('light',{}))

    def apply_look(self,data):
        # Presets and A/B/C only affect the last stage. Keep the current
        # Before/After view, masks, geometry and cached restoration intact.
        self._load_tone(data)
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self._tone_changed()

    def _apply_edits(self,data,*,reuse=False):
        previous=self._stages if reuse else None
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job=None
        self._invalidate_geometry()
        self.ratio_var.set(data.get('ratio','По контуру'))
        self.custom_w.set(data.get('custom_w','10'))
        self.custom_h.set(data.get('custom_h','15'))
        self._load_tone(data)
        self.light_brush.set(False)
        self._set_face_levels(copy.deepcopy(data.get('face_levels',[])))
        self.scan_strength.set(data.get('scan_strength',0))
        self.face_strength.set(data.get('face_strength',0))
        self.colorize_var.set(data.get('colorize',False))
        self.upscale_var.set(data.get('upscale',False))
        self.sensitivity_var.set(data.get('sensitivity',50))
        for key,var in [('lines',self.lines_var),('dust',self.dust_var),('ai_lines',self.ai_lines_var),
                        ('protect',self.protect_var)]:
            if key in data:var.set(data[key])
        self.noise_level=int(np.clip(data.get('noise',0),0,100))
        self.noise_var.set(data.get('noise_slider',self.noise_level or 35))
        method=data.get('method','Telea')
        self.method_var.set(method if method in retouch.METHODS else 'Telea')
        self.radius_var.set(data.get('inpaint_radius',2.2))
        self.strokes=copy.deepcopy(data.get('strokes',[]))
        self.auto_mask_full=data.get('_mask')
        self.auto_mask_enabled=self.auto_mask_full is not None
        self.approve_auto_var.set(self.auto_mask_enabled and data.get('auto_approved',False))
        self.glare_aligned,self.glare_mask=data.get('_glare') or (None,None)
        self.glare_enabled=bool(self.glare_aligned is not None and data.get('glare_enabled'))
        self.glare_var.set(self.glare_enabled)
        self.glare_second_path=data.get('glare_source')
        self.compare=False
        if previous is not None:
            plan=self._plan()
            plan.reuse(previous)
            self.full_rect=plan.rect
            self._stages=plan
        available=self._stages is not None and self._stages.restored is not None
        self.show_repair_var.set(data.get('show_repair',False) and (available or not self._needs_ai()))
        self.show_mask_var.set((data.get('show_mask',True) or data.get('show_repair',False))
                               and not self.show_repair_var.get())

    def _snapshot(self):
        return dict(candidates=self.border_candidates,index=self.candidate_index,cycles=self.edge_cycles.copy(),
                    scan_edits=self.scan_edits,quad=self.quad.tolist() if self.quad is not None else None,
                    curves=self.curves.tolist() if self.curves is not None else None,
                    edits=self._edits(),turns=self.result_turns.copy(),zoom_center=self.zoom_center[:],
                    clone_anchor=self.clone_anchor)

    def _remember(self,keep_sides=False,snapshot=None):
        self._clear_size()
        self.redo_stack.clear()
        if self.side_editor and not keep_sides:self.side_editor.leave()
        if self.src_full is not None:
            saved=self._snapshot() if snapshot is None else snapshot
            if self.folder.active and self._is_scan() and not saved.get('layout'):
                saved['scan_edits']={}
            self.undo_stack.append(saved)
            if len(self.undo_stack)>45:self.undo_stack.pop(0)
            self._sync_actions()

    def cancel_mode(self):
        if self.grading.picker:
            self.grading.cancel()
        elif self.manual_active:
            self.start_manual()
        else:
            self.side_action('cancel')

    def frames_menu(self):
        if self.src_full is None or self.worker_busy:return
        menu=tk.Menu(self.frame_menu,tearoff=False,bg=self.palette.bg,fg=self.palette.ink,
                     activebackground=self.palette.blue,activeforeground=self.palette.bg)
        menu.add_command(label='Добавить рамку по 4 углам',command=self.add_frame,
                         state='disabled' if len(self._scan_frames())>=32 else 'normal')
        menu.add_command(label='Удалить выбранную рамку',command=self.remove_frame,
                         state='normal' if self._is_scan() else 'disabled')
        menu.add_separator()
        menu.add_command(label='История правок',command=self.show_history)
        if hasattr(self,'frame_popup'):self.frame_popup.destroy()
        self.frame_popup=menu
        menu.tk_popup(self.frame_menu.winfo_rootx(),self.frame_menu.winfo_rooty()+self.frame_menu.winfo_height())

    def finish_flag(self,key,var):
        if self.src_full is None or self.worker_busy:return
        state=self._snapshot()
        state['edits'][key]=not var.get()
        self._remember(snapshot=state)

    def show_history(self,event=None):
        if self.worker_busy or self.src_full is None or self.manual_active or self.side_editor:return
        from edit_history import history_menu
        history_menu(self,event)

    def add_frame(self):
        if self.worker_busy or self.src_full is None or len(self._scan_frames())>=32:return
        self.manual_active=False
        self.start_manual()
        self.adding_frame=True
        self.status_var.set('Новая рамка • отметь четыре угла по кругу. Esc отменяет добавление.')

    def remove_frame(self):
        if self.worker_busy or not self._is_scan():return
        if not messagebox.askyesno('Удалить рамку',
                f'Убрать фото №{self.candidate_index+1} и его правки из разметки? Исходный файл сохранится.',
                parent=self.root):return
        self.edit_frames(None)

    def _layout_snapshot(self):
        state=self._snapshot()
        state['layout']=True
        if self.folder.active:
            r=self.folder
            state['queue']=(r.scan.states.copy(),copy.deepcopy(r.views))
        return state

    def edit_frames(self, quad):
        if self.side_editor:self.side_editor.leave()
        self.manual_active=self.adding_frame=False
        self.manual_points=[]
        r=self.folder
        if r.active:r.observe()
        self._remember(snapshot=self._layout_snapshot())
        frames=self._scan_frames()
        active=self.candidate_index if frames else 0
        if not frames:
            frames=[QuadProposal(self.quad.copy(),3.,.85,'Фото на скане',self.curves)]
        edits=[self.scan_edits.get(i,{}) for i in range(len(frames))]
        edits[active]=self._edits()
        turns=[self.result_turns.get(i if len(frames)>1 else -1,0) for i in range(len(frames))]
        if quad is None:
            for items in (frames,edits,turns):items.pop(active)
            if r.active:
                r.scan.states.pop(active)
                r.views.pop(active)
            active=min(active,len(frames)-1)
        else:
            active=len(frames)
            frames.append(QuadProposal(quad.copy(),3.,.85,'Фото на скане'))
            edits.append({})
            turns.append(0)
            if r.active:
                r.scan.states.append('work')
                r.views.append(['Вписать',[.5,.5]])
        self.edge_cycles={}
        self.border_candidates=frames if len(frames)>1 else []
        self.candidate_index=active
        self.scan_edits={i:values for i,values in enumerate(edits) if i!=active and values}
        self.result_turns=dict(enumerate(turns)) if len(frames)>1 else {-1:turns[0]}
        self.quad=frames[active].corners.copy()
        self.curves=frames[active].curves
        self.clone_anchor=None
        self._apply_edits(edits[active])
        self.zoom_var.set('Вписать')
        self.zoom_center=[.5,.5]
        if r.active:
            # A layout edit changes numbering. Keep one reversible boundary
            # between the old and new per-frame histories.
            r.stacks={active:[self.undo_stack[-1]]}
            r.redos={}
            r.activate()
        else:self._recompute_preview()
        self.status_var.set(f'Фото {active+1} из {len(frames)}. Ctrl+Z вернёт прежнюю разметку.')

    def undo(self):
        if self.worker_busy:return
        if self.side_editor:
            self.side_editor.cancel()
            return
        if self.manual_active:
            self.start_manual()
            return
        if not self.undo_stack:
            self.status_var.set('История пуста.')
            return
        self._restore_state()

    def redo(self):
        if self.worker_busy or self.side_editor or self.manual_active or not self.redo_stack:return
        self._restore_state(redo=True)

    def _restore_state(self,redo=False,render=True):
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job=None
        source,target=(self.redo_stack,self.undo_stack) if redo else (self.undo_stack,self.redo_stack)
        state=source.pop()
        layout=state.get('layout',False)
        target.append(self._layout_snapshot() if layout else self._snapshot())
        if self.folder.active and self._is_scan() and not layout:
            key=self.candidate_index
            self.edge_cycles.pop(key,None)
            if key in state['cycles']:self.edge_cycles[key]=state['cycles'][key]
            self.result_turns[key]=state['turns'].get(key,0)
        else:
            self.edge_cycles=state['cycles']
            self.scan_edits=state['scan_edits']
            self.border_candidates=state['candidates']
            self.candidate_index=state['index']
            self.result_turns=state['turns']
        self.zoom_center=state['zoom_center']
        self.clone_anchor=state['clone_anchor']
        self.quad=np.asarray(state['quad'],np.float32)
        self.curves=np.asarray(state['curves'],np.float32) if state.get('curves') is not None else None
        self._apply_edits(state['edits'],reuse=not layout)
        if self.auto_mask_enabled and not self.approve_auto_var.get():
            self.show_mask_var.set(True)
            self.show_repair_var.set(False)
        if self.folder.active and layout:
            r=self.folder
            r.scan.states,r.views=state['queue']
            r.stacks={r.frame:self.undo_stack}
            r.redos={r.frame:self.redo_stack}
            r.activate()
        elif render:
            self._recompute_preview()
        self._sync_actions()
        self.status_var.set('Изменение повторено.' if redo else 'Последнее изменение отменено.')

    def _reframe(self):
        # Use the original drag checkpoint even after several low-res previews.
        state=self.undo_stack[-1]
        edits=state['edits']
        if (state['curves'] is None and self.curves is None and
                (edits['_mask'] is not None or edits['_glare'] is not None or edits['face_levels']
                 or edits['strokes'] or edits['light'].get('brush'))):
            from frame_geometry import reframe
            try:
                changed=reframe(edits,state['quad'],self.quad,self._full_size(),self.rotate_count)
            except ValueError:
                self._invalidate_geometry()
                return
            changed.update(ratio=self.ratio_var.get(),custom_w=self.custom_w.get(),custom_h=self.custom_h.get())
            self._apply_edits(changed)
        else:
            self._invalidate_geometry()

    def _invalidate_geometry(self):
        self.preview.cancel()
        self._fit_before,self._fit_after=ToneCache(),ToneCache()
        self._preview_limit=None
        self._clear_size()
        self._set_face_levels([])
        self._stages=self._preview_input=None
        self.glare_var.set(False)
        self.full_rect=self.full_base=self.full_repaired=self.preview_repaired=None
        self.auto_mask_full=None
        self.mask_id=None
        self.auto_mask_enabled=False
        self.approve_auto_var.set(False)
        self.glare_enabled=False;self.glare_aligned=None;self.glare_mask=None

    def _invalidate_tone(self,drag=False):
        self.preview.cancel(keep_quick=drag)
        # Colour is downstream of the mask, SCUNet and the repair engine.
        self._clear_size()
        self.full_base=self.full_repaired=self.preview_repaired=None

    def _recompute_preview(self,tone_only=False):
        if self.src_work is None:return
        try:
            tone=self._tone()
            limit=1152 if len(tone)>5 else 1600
            # A mixer drag reuses the rectified frame and the profile thumbnails.
            if not tone_only or self.corrected_preview is None or self._preview_limit!=limit:
                self.corrected_preview=rectify(self.src_work,self.quad,self._ratio(),width_limit=limit,curves=self.curves)
                self._preview_limit=limit
                studio_ui.refresh_looks(self)
            self.working_preview=adjust_photo(self.corrected_preview,*tone,cache=self._fit_before)
            if self.preview_repaired is not None and self.preview_repaired.shape[:2]!=self.working_preview.shape[:2]:
                self.preview_repaired=None
            self.last_ratio=(self.ratio_var.get(),self.custom_w.get(),self.custom_h.get())
            self._draw_both()
        except Exception as exc:
            self.status_var.set(f'Ошибка геометрии или пропорций: {exc}')
            self._draw_left()

    def _geometry_changed(self):
        if self.src_full is None:return
        saved=self._snapshot()
        if hasattr(self,'last_ratio'):
            saved['edits'].update(zip(('ratio','custom_w','custom_h'),self.last_ratio))
        self._remember(snapshot=saved)
        self._reframe()
        self._recompute_preview()
        self.status_var.set('Геометрия изменена. Проверь положение ретуши.')

    def _set_color_mode(self,mode):
        self.color_mode=mode
        self.color_label.set(COLOR_MODES[mode])
        mono=mode!='color'
        self.spots_scale.configure(state='disabled' if mono else 'normal')
        if mono:self.colorize_var.set(False)
        has_rgb=self.src_full is not None and self.src_full.ndim==3
        adjustable=mode not in ('color','neutral') and (mode!='scan' or has_rgb)
        self.bw_scale.configure(state='normal' if adjustable else 'disabled')
        for scale in self.mix_scales:
            scale.configure(state='normal' if mono and has_rgb else 'disabled')
        self._sync_panel()
        for control in self.look_buttons.values():
            control.state(['disabled' if self.src_full is None else '!disabled'])

    def reset_bw(self,band=None):
        if not self.worker_busy and self.src_full is not None and self.color_mode!='color':
            if band is not None and not band.get():return 'break'
            self._remember()
            if band is not None:
                band.set(0)
            else:
                self.bw_strength.set(100)
                for var in self.bw_mix:var.set(0)
            self._tone_changed()
        return 'break'

    def change_color(self):
        mode=next(k for k,label in COLOR_MODES.items() if label==self.color_label.get())
        if self.src_full is None or self.worker_busy or mode==self.color_mode:
            self.color_label.set(COLOR_MODES[self.color_mode])
            return
        self._remember()
        self._set_color_mode(mode)
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self._tone_changed()
        if not self.worker_busy:
            if mode!='color' and self.src_full.ndim==2:
                self.status_var.set('Одноканальный снимок • Микшер недоступен. Для изменения тонов попробуй «Плёнка» или «Матовый».')
                return
            self.status_var.set({
                'color':'Исходный цвет сохранён. Остальные правки остаются в силе.',
                'scan':'ЧБ для сканов. Подавляет выбросы одного цветового канала без размытия.',
                'neutral':'Нейтральный ЧБ. Яркость рассчитана по всем трём каналам.',
                'portrait':'Портрет • Мягкие тени и более светлые оттенки кожи.',
                'landscape':'Пейзаж • Более светлая зелень и тёмное небо.',
                'film':'Плёнка • Плотные тени и плавные переходы в светах.',
                'matte':'Матовый • Приподнятый чёрный и мягкий белый.',
                'contrast':'Контраст • Глубокие тени и яркие света.',
                'bright':'Светлый • Осветляет тени и средние тона.',
            }.get(mode,COLOR_MODES[mode]+' • В результате останутся только оттенки серого.'))

    def _set_light_controls(self,values):
        if self.worker_busy or self.src_full is None:return
        self._remember()
        for key,var in self.light_vars.items():var.set(values.get(key,0))
        self._tone_changed()
        self.status_var.set('Свет обновлён. Правки войдут в экспорт. Ctrl+Z отменяет изменение.')

    def light_preset_apply(self):
        self._set_light_controls(dict(clahe=38,retinex=28,shadows=12,highlights=-24))

    def reset_light(self):
        self._set_light_controls({})

    def toggle_light_brush(self):
        if self.light_brush.get():
            self.view_repair('mask')
            self.status_var.set('Кисть света активна. Проведи по фото или щёлкни один раз. ПКМ стирает коррекцию.')

    def clear_light_brush(self):
        if self.worker_busy or not self.light_strokes:return
        self._remember()
        self.light_strokes=[]
        self._tone_changed()

    def _tone_slider(self,*args):
        if self.src_full is None or self.worker_busy:return
        if self._is_before():self.show_repair_var.set(True)
        self._invalidate_tone(drag=True)
        self.preview.drag()
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self.preview_job=self.root.after(135,self._tone_changed,False)

    def _tone_changed(self,editing=True):
        if self.src_full is None:return
        if self.worker_busy:
            self.preview_job=self.root.after(100,self._tone_changed,editing)
            return
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self.preview_job=None
        if editing and self._is_before():self.show_repair_var.set(True)
        self._invalidate_tone()
        self._recompute_preview(tone_only=True)
        if not self.worker_busy:self.preview.schedule()

    def _invalidate_repair(self):
        self.preview.cancel()
        self._fit_after=ToneCache()
        self.full_repaired=self.preview_repaired=self._preview_input=None

    def _repair_changed(self):
        self._clear_size()
        if self.method_var.get()=='LaMa • ИИ' and not ai_pack.ready():
            self.method_var.set('Telea')
            messagebox.showinfo('LaMa',ai_pack.INSTALL_NOTE,parent=self.root)
        self._invalidate_repair()
        if self.method_var.get()=='Бигармоника':
            if not retouch.available():
                messagebox.showinfo('Дополнительная ретушь',retouch.INSTALL_NOTE,parent=self.root)
                self.method_var.set('Telea')
            else:
                self.status_var.set('Бигармоника подходит для тонких царапин. Результат зависит от формы маски, радиус не нужен.')
        if self.strokes or self.auto_mask_enabled:
            self.view_repair('after')
        else:
            self._draw_right()

    def _detect_corners(self,candidates):
        """Find several independent candidate outlines, without altering pixels."""
        self.manual_active=False
        self.manual_points=[]
        self.scan_edits={}
        self.light_strokes=[]
        self.edge_cycles={}
        self.result_turns={}
        self.border_candidates=candidates
        self.candidate_index=0
        if self.border_candidates:
            best=self.border_candidates[0]
            self.quad=best.corners.copy()
            self.curves=best.curves.copy() if best.curves is not None else None
            if self.curves is not None:
                return 'Найдены кривые края. Маленькие точки позволяют уточнить изгиб; границы вне кадра сохранены.'
            if best.origin=='По прямому углу':
                return 'Край за пределами скана. Рамка выровнена по видимым сторонам.'
            if best.origin.startswith('Телефон'):
                return 'Съёмка под углом. Поля обрезаны на 0,9% с каждой стороны. «Другой вариант» покажет край бумаги.'
            if best.origin=='Весь кадр':
                return 'Внешние края неясны. Сохранён весь кадр. Можно выбрать другой вариант или указать углы.'
            if best.origin == 'Фото на скане':
                return f'Фото на скане • {len(self.border_candidates)}. Нажми внутри нужной рамки и проверь её края.'
            certainty=('По фону выделена бумага; невидимые края совпадают с границей кадра. Проверь разметку.'
                       if best.origin.startswith('Бумага/фон') else
                       ('Низкая уверенность, проверь углы!' if best.evidence < .21 or best.score < 1.18
                        else 'Предложены углы.'))
            return f'{certainty} Метод: {best.origin}; вариантов: {len(self.border_candidates)}.'
        h,w=self.src_work.shape[:2]
        self.quad=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        self.curves=None
        return 'Контур не определён. Нажми «4 угла вручную» и отметь углы бумаги.'

    def auto_detect(self):
        if self.src_work is None or self.worker_busy:return
        if self.folder.active:return self.folder.redetect()
        from scan_auto import initial_frames, initial_turns
        small=self.src_work
        shape=self.src_full.shape
        old=self._scan_frames()
        edits={**self.scan_edits,self.candidate_index:self._edits()}
        turns=self.result_turns.copy()
        def detect(report):
            frames=initial_frames(small,photo_quad_candidates(small,maximum=32),shape)
            scan=len(frames)>1 and frames[0].origin=='Фото на скане'
            if not old and not scan:
                return frames,{},turns
            suggested=initial_turns(small,frames,report)
            saved={}
            if old and scan:
                # A repeat search can reorder the proposals. Keep the exact crop
                # and associated mask only on a unique match, never by list index.
                used=set()
                for i,item in enumerate(frames):
                    matches=[j for j,p in enumerate(old)
                             if cv2.intersectConvexConvex(p.corners,item.corners)[0] >
                             .65*max(cv2.contourArea(p.corners),cv2.contourArea(item.corners))]
                    if len(matches)!=1 or matches[0] in used:continue
                    j=matches[0]
                    used.add(j)
                    suggested[i]=turns.get(j,0)
                    if j in edits:
                        saved[i]=edits[j]
                        frames[i]=old[j]
            return frames,saved,suggested
        def finish(result):
            candidates,saved,suggested=result
            self._remember()
            note=self._detect_corners(candidates)
            self.result_turns=suggested
            self.scan_edits=saved
            if old or self._is_scan():
                self._apply_edits(saved.get(0,{}))
                if old:note=f'Сохранены правки для {len(saved)} фото. Ctrl+Z вернёт прошлую разметку.'
            else:
                self._invalidate_geometry()
            self._recompute_preview()
            self.status_var.set(note)
        self._run('Поиск границ',detect,finish)

    def _is_scan(self):
        return len(self.border_candidates)>1 and self.border_candidates[0].origin=='Фото на скане'

    def side_action(self,action):
        if self.side_editor and not self.worker_busy:
            getattr(self.side_editor,action)()
            return 'break'

    def start_sides(self):
        if self.src_full is None or self.worker_busy or self.side_editor:return
        self.manual_active=False
        self.manual_points=[]
        self.active_corner=self.active_curve=None
        if self.expanded:self.toggle_result()
        self.left_canvas.focus_set()
        self.side_editor=SideEditor(self)
        self._draw_left()

    def _cycle_key(self):
        return self.candidate_index if self._is_scan() else -1

    def _edge_position(self):
        cycle=self.edge_cycles.get(self._cycle_key())
        if not cycle:return None
        options,original_ratio=cycle
        for index,option in enumerate(options):
            if not np.array_equal(self.quad,option.corners):continue
            if ((self.curves is None and option.curves is None) or
                    np.array_equal(self.curves,option.curves)):
                return options,original_ratio,index
        return None

    def _advance_edge(self,options,original_ratio,index):
        if len(options)<2:
            self.status_var.set('Других надёжных границ нет. Попробуй «По двум сторонам» или перетащи углы.')
            return
        index=(index+1)%len(options)
        proposal=options[index]
        self._remember()
        self.edge_cycles[self._cycle_key()]=(options,original_ratio)
        if proposal.origin=='По двум сторонам':
            self.ratio_var.set('По контуру')
        elif options[index-1].origin=='По двум сторонам':
            self.ratio_var.set(original_ratio)
        self._apply_print_edges(proposal)
        prefix=f'Фото №{self.candidate_index+1}  ·  ' if self._is_scan() else ''
        self.status_var.set(f'{prefix}Границы {index+1}/{len(options)}  ·  {proposal.origin}. Ещё одно нажатие переключит вариант. Ctrl+Z — назад.')

    def review_edges(self):
        if self.src_full is None or self.worker_busy:return
        if self.side_editor:self.side_editor.leave()
        cycle=self._edge_position()
        if cycle:
            self._advance_edge(*cycle)
            return
        frames=self._scan_frames()
        if frames:
            index=self.candidate_index
        else:
            frames=[QuadProposal(self.quad.copy(),0.,0.,'Текущая рамка',self.curves)]
            index=0
        source=self.src_full
        shape=self.src_work.shape
        def finish(result):
            if self._is_scan() and frames[index].original is not None:
                old=frames[index].original
                if all(np.max(np.abs(old-item.corners))>.1 for item in result.options):
                    result.options.insert(1,QuadProposal(old,3.,.85,'До выравнивания'))
            if not self._is_scan():
                for option in reversed(self.border_candidates):
                    if option.origin.startswith('Телефон') and all(
                            np.max(np.linalg.norm((option.corners-old.corners)*result.scale,axis=1))>1.5
                            for old in result.options):
                        result.options.insert(1,option)
            self._advance_edge(result.options,self.ratio_var.get(),0)
        self._run('Уточнение границ фото',lambda report:review_print(source,shape,frames,index),finish)

    def _apply_print_edges(self,proposal):
        self.manual_active=False
        self.manual_points=[]
        self.quad=proposal.corners.copy()
        self.curves=None if proposal.curves is None else proposal.curves.copy()
        if self._is_scan():
            self.border_candidates=self._scan_frames()
        self.zoom_var.set('Вписать')
        self.zoom_center=[.5,.5]
        self._reframe()
        self._recompute_preview()

    def _scan_frames(self):
        if not self._is_scan():return []
        frames=self.border_candidates.copy()
        frames[self.candidate_index]=replace(frames[self.candidate_index],
            corners=self.quad.copy(),curves=None if self.curves is None else self.curves.copy())
        return frames

    def next_candidate(self):
        if self.src_work is None:return
        self.manual_active=False;self.manual_points=[]
        if len(self.border_candidates)<2:
            self.status_var.set('Других вариантов не обнаружено. Укажи углы вручную.');return
        self._select_candidate((self.candidate_index+1)%len(self.border_candidates))

    def _select_candidate(self,index):
        if self.folder.active and self._is_scan():
            return self.folder.select(index)
        self._remember()
        if self._is_scan():
            self.border_candidates=self._scan_frames()
            self.scan_edits={**self.scan_edits,self.candidate_index:self._edits()}
            self.clone_anchor=None
            self.zoom_center=[.5,.5]
        self.candidate_index=index
        selected=self.border_candidates[self.candidate_index]
        self.quad=selected.corners.copy()
        self.curves=selected.curves.copy() if selected.curves is not None else None
        if self._is_scan():
            self._apply_edits(self.scan_edits.get(index,{}))
        else:
            self._invalidate_geometry()
        self._recompute_preview()
        if selected.origin == 'Фото на скане':
            self.status_var.set(f'Фото {self.candidate_index+1}/{len(self.border_candidates)} на скане. '
                                'Проверь четыре края перед экспортом.')
            return
        self.status_var.set(f'Вариант {self.candidate_index+1}/{len(self.border_candidates)}: '
                            f'{selected.origin}. Проверь, совпадают ли все четыре края.')

    def _toggle_curves(self):
        if self.quad is None:
            self.curve_var.set(False)
            return
        self._remember()
        if self.curve_var.get():
            if self.curves is None:
                self.curves=straight_curves(self.quad)
            note='Кривые края включены. Перетаскивай маленькие точки вдоль контура.'
        else:
            self.curves=None
            note='Прямые края включены.'
        self.manual_active=False;self.manual_points=[]
        self._invalidate_geometry();self._recompute_preview()
        self.status_var.set(note)

    def use_full_frame(self):
        if self.src_work is None or self.worker_busy:return
        if self.folder.active and self._is_scan():
            self.status_var.set('Для всего скана открой этот файл через «Открыть фото».')
            return
        self._remember()
        h,w=self.src_work.shape[:2]
        if self._is_scan():
            self.border_candidates=[]
            self.result_turns={}
            self.scan_edits={}
            self._apply_edits({})
        self.quad=np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
        self.curves=None
        self.manual_active=False
        self.manual_points=[]
        self.ratio_var.set('По контуру')
        self._invalidate_geometry()
        self._recompute_preview()
        self.status_var.set('Выбран весь кадр в исходном разрешении. Ctrl+Z вернёт предыдущую рамку.')

    def start_manual(self):
        if self.side_editor:self.side_editor.leave()
        if self.src_work is None:return
        if self.expanded:self.toggle_result()
        self.adding_frame=False
        self.manual_active=not self.manual_active
        self.manual_points=[]
        self._draw_left()
        if self.manual_active:
            self.status_var.set('Отметь четыре угла бумажной фотографии кликами мышью, по кругу. '
                                'Установив последнюю точку, сразу увидишь результат.')
        else:
            self.status_var.set('Ручная разметка отменена.')

    @property
    def rotate_count(self):
        return self.result_turns.get(self._cycle_key(),0)

    def rotate(self,k):
        if self.src_full is None or self.worker_busy:return
        self._remember()
        if self.face_levels:
            self._set_face_levels([[*rotate_point([u,v],k),level] for u,v,level in self.face_levels])
        self.result_turns[self._cycle_key()]=(self.rotate_count+k)%4
        self.zoom_center=rotate_point(self.zoom_center,k)
        studio_ui.refresh_looks(self)
        self._draw_right()
        label=f'Фото №{self.candidate_index+1}' if self._is_scan() else 'Результат'
        orientation=('без поворота','90° влево','180°','90° вправо')[self.rotate_count]
        self.status_var.set(f'{label} · {orientation}. Оригинал и рамки сохранены.')

    def toggle_result(self):
        if self.src_full is None or self.worker_busy or self.painting or self.sliding:return
        if self.side_editor or self.manual_active or self.active_corner is not None or self.active_curve is not None:
            self.status_var.set('Заверши разметку рамки, чтобы развернуть результат.')
            return
        self.expanded=not self.expanded
        if self.expanded:
            self.original_pane.grid_remove()
            self.result_pane.grid_configure(column=0,columnspan=2,padx=0)
        else:
            self.original_pane.grid()
            self.result_pane.grid_configure(column=1,columnspan=1,padx=(7,0))
        self.expand_button.configure(text='Показать оригинал' if self.expanded else 'Развернуть')
        self.left_mapping=self.right_mapping=None
        self._schedule_render()

    def _schedule_render(self):
        if self.render_job is not None:self.root.after_cancel(self.render_job)
        self.render_job=self.root.after(80,self._draw_both)

    def _draw_both(self):
        self.render_job=None;self._draw_left();self._draw_right()

    def _fit_canvas(self,canvas,arr,side):
        cw,ch=canvas.winfo_width(),canvas.winfo_height()
        if cw<50 or ch<50:return
        h,w=arr.shape[:2]
        scale=min((cw-18)/w,(ch-18)/h)
        dw,dh=max(1,round(w*scale)),max(1,round(h*scale))
        x0,y0=(cw-dw)//2,(ch-dh)//2
        # Reuse the scan during pointer motion. Only the overlays have changed.
        key=(id(arr),dw,dh)
        if side=='left' and getattr(self,'_left_key',None)==key:
            picture=self.left_image
        else:
            picture=ImageTk.PhotoImage(Image.fromarray(display_rgb(arr)).resize((dw,dh),Image.Resampling.LANCZOS),master=self.root)
            if side=='left':self._left_key=key
        canvas.create_image(x0,y0,anchor='nw',image=picture)
        mapping=(x0,y0,scale,0,0,w,h)
        if side=='left':self.left_image=picture;self.left_mapping=mapping
        else:self.right_image=picture;self.right_mapping=mapping
        return mapping

    def _draw_left(self):
        self.curve_var.set(self.curves is not None)
        c=self.left_canvas;c.delete('all')
        if self.src_work is None:
            self.left_mapping=None
            return
        self.welcome.place_forget()
        self._sync_actions()
        h,w=self.src_full.shape[:2]
        name=Path(self.source_path).name
        if len(name)>38:name=name[:28]+'…'+name[-8:]
        self.file_var.set(f'{name}    ·    {w} × {h}    ·    {self.src_full.itemsize*8} бит')
        scan=self._is_scan()
        if scan and not self.folder.active:
            self.batch_button.configure(text=f'Экспорт всех с правками  ·  {len(self.border_candidates)}')
            if not self.batch_button.winfo_manager():
                self.batch_button.pack(side='right',padx=12,before=self.file_label)
            self.batch_button.state(['disabled' if self.side_editor or self.manual_active else '!disabled'])
        else:
            self.batch_button.pack_forget()
        self.detect_button.configure(text='Найти все' if scan else 'Найти контур')
        self.next_button.configure(text='Следующее фото' if scan else 'Другой вариант')
        self.count_var.set(f'Фото {self.candidate_index+1} из {len(self.border_candidates)}' if scan else '')
        cycle=self._edge_position()
        self.edge_button.configure(text=f'Границы  {cycle[2]+1}/{len(cycle[0])}' if cycle else 'Уточнить границы')
        if self.expanded:return
        mapping=self._fit_canvas(c,self.src_work,'left')
        if mapping is None:return
        x0,y0,s,*_=mapping
        if scan:
            for j,proposal in enumerate(self.border_candidates):
                if j==self.candidate_index:continue
                poly=proposal.corners*s+[x0,y0]
                c.create_polygon(*poly.ravel(),fill='',outline='#ffffff',width=2,dash=(5,4))
                x,y=poly.mean(axis=0)
                c.create_oval(x-11,y-11,x+11,y+11,fill=self.palette.inverse,outline=self.palette.on_inverse)
                c.create_text(x,y,text=str(j+1),fill=self.palette.on_inverse,font=('Segoe UI',-12,'bold'))
        points=[(x0+x*s,y0+y*s) for x,y in self.quad]
        if self.side_editor:
            self.side_editor.draw(np.array(points))
            return
        outline=points if self.curves is None else (self.curves.reshape(-1,2)*s+[x0,y0]).tolist()
        c.create_polygon(*[v for xy in outline for v in xy],fill='',outline=ACCENT,width=2.3)
        if self.curves is not None:
            for edge,index in self._curve_handles():
                x,y=self.curves[edge,index]*s+[x0,y0]
                c.create_oval(x-4.5,y-4.5,x+4.5,y+4.5,fill=ACCENT,outline='white')
        for i,(x,y) in enumerate(points):
            c.create_oval(x-8,y-8,x+8,y+8,fill=ACCENT,outline='white')
            c.create_text(x,y,text=str(i+1),fill='#ffffff',font=('Segoe UI',8,'bold'))
        if self.manual_active:
            c.create_rectangle(x0+8,y0+8,x0+288,y0+33,fill=self.palette.inverse,outline=RED)
            c.create_text(x0+16,y0+20,text=f'Ручные углы: {len(self.manual_points)}/4',
                          fill=self.palette.on_inverse,anchor='w',font=('Segoe UI',11,'bold'))
            for i,(px,py) in enumerate(self.manual_points):
                sx,sy=x0+px*s,y0+py*s
                c.create_oval(sx-7,sy-7,sx+7,sy+7,fill=RED,outline='white')
                c.create_text(sx+13,sy,text=str(i+1),fill='#ffffff')

    def _left_hover(self,e):
        if self.src_work is None or self.left_mapping is None:return
        if self.side_editor and self.side_editor.mode!='points':return self.side_editor.hover(e)
        mapping=self.left_mapping
        p=self._pixel(mapping,e.x,e.y)
        self.left_canvas.delete('loupe')
        if p is None:
            self._corner_hint(e)
            return
        x,y=p;h,w=self.src_work.shape[:2]
        radius=22
        x1,x2=max(0,x-radius),min(w,x+radius)
        y1,y2=max(0,y-radius),min(h,y+radius)
        crop=display_rgb(self.src_work[y1:y2,x1:x2])
        if crop.size==0:return
        magnified=Image.fromarray(crop).resize((160,160),Image.Resampling.NEAREST)
        self.loupe_image=ImageTk.PhotoImage(magnified,master=self.root)
        cw=self.left_canvas.winfo_width()
        if self.active_corner is not None:
            x0,y0,scale,*_=mapping
            bx,by=loupe_position(cw,self.left_canvas.winfo_height(),
                                 self.quad*scale+[x0,y0],self.active_corner)
        else:
            bx,by=(8 if e.x>cw-180 and e.y<180 else max(5,cw-171)),8
        self.left_canvas.create_rectangle(bx-2,by-2,bx+162,by+162,fill=self.palette.well,
                                           outline=ACCENT,tags=('loupe','magnification'))
        self.left_canvas.create_image(bx,by,anchor='nw',image=self.loupe_image,tags=('loupe','magnification'))
        self.left_canvas.create_line(bx+80,by,bx+80,by+160,fill=RED,tags=('loupe','magnification'))
        self.left_canvas.create_line(bx,by+80,bx+160,by+80,fill=RED,tags=('loupe','magnification'))
        self.left_canvas.tag_raise('loupe')
        self._corner_hint(e)

    def _corner_hint(self,e):
        if self.quad is None or self.left_mapping is None:return
        if self.side_editor and self.side_editor.mode=="points":return
        x0,y0,scale,*_=self.left_mapping
        pointer=(e.x,e.y)
        if self.manual_active:
            points=list(self.manual_points)
            p=self._pixel(self.left_mapping,*pointer)
            if len(points)<2 or p is None:return
            points.append(p)
            q=np.float64(points)
            factor=(np.array(self.src_full.shape[1::-1])-1)/(np.array(self.src_work.shape[1::-1])-1)
            draw_angle(self.left_canvas,self.palette,q*factor,q*scale+[x0,y0],pointer,len(q)-2)
        else:
            draw_angle(self.left_canvas,self.palette,self._full_quad(),
                       self.quad*scale+[x0,y0],pointer,self.active_corner,
                       neighbors=self.active_corner is not None)

    @staticmethod
    def _pixel(mapping,cx,cy):
        if mapping is None:return None
        x0,y0,scale,cropx,cropy,w,h=mapping
        x=(cx-x0)/scale+cropx;y=(cy-y0)/scale+cropy
        if x<0 or y<0 or x>=w or y>=h:return None
        return (int(x),int(y))

    def _normalized(self,mapping,cx,cy):
        p=self._pixel(mapping,cx,cy)
        if p is None:return None
        return rotate_point([p[0]/max(1,mapping[5]-1),p[1]/max(1,mapping[6]-1)],-self.rotate_count)

    def _curve_handles(self):
        if self.curves is None:
            return []
        count=self.curves.shape[1]-1
        indices=sorted(set(round(count*t) for t in (.25,.5,.75))-{0,count})
        return [(edge,index) for edge in range(4) for index in indices]

    def _corner_start(self,e):
        if self.side_editor:return self.side_editor.press(e)
        if self.src_work is None:
            self.open_dialog()
            return
        if self.quad is None or self.left_mapping is None:return
        if self.manual_active:
            p=self._pixel(self.left_mapping,e.x,e.y)
            if p is None:return
            self.manual_points.append(p)
            if len(self.manual_points)==4:
                candidate=order_quad(np.asarray(self.manual_points,np.float32))
                if is_valid_quad(candidate):
                    if self.adding_frame:
                        self.edit_frames(candidate)
                        return
                    self._remember()
                    self.quad=candidate
                    self.curves=None
                    self.manual_active=False;self.manual_points=[]
                    if not self._is_scan():self.border_candidates=[]
                    self._reframe();self._recompute_preview()
                    self.status_var.set('Четыре угла установлены. Потяни за точки для точной настройки.')
                else:
                    self.manual_points=[]
                    self.status_var.set('Углы образуют неправильный четырёхугольник. Попробуй ещё раз.')
            self._draw_left()
            return
        x0,y0,s,*_=self.left_mapping
        pts=self.quad*s+[x0,y0]
        handles=self._curve_handles()
        if handles:
            pts=np.vstack([pts,np.array([self.curves[edge,index] for edge,index in handles])*s+[x0,y0]])
        distances=np.linalg.norm(pts-np.float32([e.x,e.y]),axis=1)
        nearest=int(np.argmin(distances))
        if distances[nearest]>22:
            if self._is_scan():
                for index,item in enumerate(self.border_candidates):
                    if index!=self.candidate_index and cv2.pointPolygonTest(
                            item.corners,((e.x-x0)/s,(e.y-y0)/s),False)>=0:
                        self._select_candidate(index)
                        return
            self.status_var.set('Перетаскивай точки на контуре или выбери «4 угла вручную».')
            return
        self.active_corner=nearest if nearest<4 else None
        self.active_curve=handles[nearest-4] if nearest>=4 else None
        self._remember()
        self._corner_drag(e)

    def _corner_drag(self,e):
        if self.side_editor:return self.side_editor.move(e)
        if self.manual_active or self.quad is None:return
        if self.active_corner is None and self.active_curve is None:return
        p=self._pixel(self.left_mapping,e.x,e.y)
        if p is None:return
        potential=self.quad.copy()
        curves=self.curves.copy() if self.curves is not None else None
        if self.active_curve is not None and curves is not None:
            edge,index=self.active_curve
            # Move the local section smoothly, keeping the adjacent handles fixed.
            count=curves.shape[1]-1
            distance=np.abs(np.arange(count+1)-index)
            weight=np.maximum(0,1-distance/max(1,count/4))
            weight=(.5-.5*np.cos(np.pi*weight)).astype(np.float32)
            weight[[0,-1]]=0
            curves[edge]+=weight[:,None]*(np.float32(p)-curves[edge,index])
        elif self.active_corner is not None:
            i=self.active_corner
            delta=np.float32(p)-potential[i]
            potential[i]=p
            if curves is not None:
                t=np.linspace(0,1,curves.shape[1],dtype=np.float32)[:,None]
                curves[i]+=(1-t)*delta
                curves[(i-1)%4]+=t*delta
        if is_valid_quad(potential) and (curves is None or is_valid_curves(potential,curves)):
            self.quad=potential
            self.curves=curves
            self._draw_left()
            self._left_hover(e)
            if self.preview_job is not None:self.root.after_cancel(self.preview_job)
            self.preview_job=self.root.after(160,lambda:self._recompute_after_corner(e))

    def _recompute_after_corner(self,e):
        self.preview_job=None
        self._invalidate_geometry();self._recompute_preview()
        if self.active_corner is not None:self._left_hover(e)

    def _corner_finish(self,e):
        if self.side_editor:return self.side_editor.release(e)
        if self.active_corner is not None or self.active_curve is not None:
            self.active_corner=None;self.active_curve=None
            if self.preview_job is not None:self.root.after_cancel(self.preview_job)
            self.preview_job=None
            self._reframe();self._recompute_preview()
            self._left_hover(e)
            self.status_var.set('Углы изменены. Проверь соотношение сторон и положение ретуши.')

    def _auto_for_shape(self,shape):
        if not self.auto_mask_enabled or self.auto_mask_full is None:return None
        h,w=shape
        if self.auto_mask_full.shape==(h,w):return self.auto_mask_full
        if getattr(self,'mask_preview_shape',None)!=shape or getattr(self,'mask_id',None)!=id(self.auto_mask_full):
            smaller=cv2.resize(self.auto_mask_full,(w,h),interpolation=cv2.INTER_AREA)
            self.mask_preview=(smaller>30).astype(np.uint8)*255
            self.mask_preview_shape=shape
            self.mask_id=id(self.auto_mask_full)
        return self.mask_preview

    def install_ai(self):
        if self.worker_busy:return
        root=ai_pack.directory()
        if ai_pack.ready():
            messagebox.showinfo('Модели ИИ',f'Модели установлены.\n{root}',parent=self.root)
            return
        if ai_pack.target()=='win32-x86_64':
            gpu=messagebox.askyesnocancel('Модели ИИ',
                  'Да — NVIDIA с поддержкой CUDA, нужно 12 ГБ.\n'
                  'Нет — процессор, нужно 5 ГБ.\n\n'
                  f'Python, PyTorch и четыре модели будут установлены в\n{root}',
                  parent=self.root)
            if gpu is None:return
        else:
            gpu=False
            if not messagebox.askokcancel('Модели ИИ',
                    f'Установить Python, PyTorch и четыре модели для процессора? '
                    f'Нужно 5 ГБ свободного места.\n{root}',parent=self.root):return
        device='cu118' if gpu else 'cpu'
        try:
            ai_pack.packages(device)
            root.parent.mkdir(parents=True,exist_ok=True)
            if not ai_pack.interpreter(root).exists() and shutil.disk_usage(root.parent).free<(12 if gpu else 5)*1024**3:
                folder=filedialog.askdirectory(parent=self.root,
                       title='Недостаточно места. Выбери другой диск или папку')
                if not folder:return
                root=Path(folder)/'PhotoRect-AI'
        except (ValueError,OSError) as exc:
            messagebox.showerror('Модели ИИ',str(exc),parent=self.root)
            return
        def finish(_):
            self.ai_lines_var.set(True)
            self.protect_var.set('Глаза и рот')
            self.ai_label.set('Сведения о моделях ИИ')
            self.status_var.set(f'Модели готовы • {root}')
        self._run('Установка ИИ',lambda report:ai_pack.install(root,device,report),finish,True)

    def _sync_noise_ui(self):
        current=self.noise_level
        requested=self.noise_var.get()
        self.noise_reset.state(['!disabled' if current else 'disabled'])
        enabled=self.src_full is not None and requested!=current
        self.noise_apply.state(['!disabled' if enabled else 'disabled'])
        note=f'В экспорт войдёт {current}%' if current else 'Шумоподавление выключено'
        if current and requested!=current:
            note+=f'  •  выбрано {requested}%'
        self.noise_note.configure(text=note,style='Status.TLabel' if current else 'Muted.TLabel')
        self.noise_apply.configure(text='Применено' if current and current==requested
                                    else 'Применить шумоподавление')

    def _sync_panel(self,*_):
        loaded=self.src_full is not None
        tone=(self.contrast_var.get(),self.brightness_var.get(),self.illumination_var.get())
        light=any(v.get() for v in self.light_vars.values())
        mono=self.color_mode!='color' and (self.bw_strength.get()!=100 or any(v.get() for v in self.bw_mix))
        faces=any(row[2] for row in self.face_levels) if self.face_levels else self.face_strength.get()
        finish=faces or self.scan_strength.get() or self.colorize_var.get() or self.upscale_var.get()
        for control,enabled in ((self.tone_reset,tone!=(100,0,0)),(self.light_reset,light),
                                (self.bw_reset,mono),(self.fade_reset,self.fade_var.get()),
                                (self.finish_button,finish),(self.glare_check,self.glare_aligned is not None)):
            control.state(['!disabled' if loaded and enabled else 'disabled'])

    def reset_tone(self):
        if self.src_full is None or self.worker_busy:return
        self._remember()
        self.contrast_var.set(100)
        self.brightness_var.set(0)
        self.illumination_var.set(0)
        self._tone_changed()

    def reset_fade(self):
        if self.src_full is None or self.worker_busy:return
        self._remember()
        self.fade_var.set(0)
        self._tone_changed()

    def _sync_actions(self):
        loaded=self.src_full is not None
        self.light_toggle.state(['!disabled' if loaded else 'disabled'])
        self.color_box.state(['!disabled' if loaded else 'disabled'])
        state=(loaded,bool(self.undo_stack),bool(self.redo_stack),bool(self.side_editor),self.manual_active,len(self.border_candidates)>1)
        if getattr(self,'_actions_state',None)==state:return
        self._actions_state=state
        self.manual_button.configure(text='Отменить разметку' if self.manual_active else '4 угла вручную',
                                     style='Panel.Solid.TButton' if self.manual_active else 'Quiet.TButton')
        for btn in (self.curve_check,*self.tool_buttons.values(),*self.photo_buttons):
            btn.state(['!disabled' if loaded else 'disabled'])
        self.redo_button.state(['!disabled' if self.redo_stack and not self.side_editor else 'disabled'])
        self.undo_button.state(['!disabled' if self.undo_stack or self.side_editor else 'disabled'])
        self.expand_button.state(['!disabled' if loaded and not self.side_editor and not self.manual_active else 'disabled'])
        self.next_button.state(['!disabled' if len(self.border_candidates)>1 else 'disabled'])
        if self.folder and self.folder.active and self.folder.scan.states:
            self.folder.strip.protect_actions()

    def _sync_repair_ui(self):
        # Viewing the mask or the result must not implicitly approve a proposal.
        found=self.auto_mask_enabled and self.auto_mask_full is not None
        applied=found and self.approve_auto_var.get()
        view=('compare' if self.compare else 'after' if self.show_repair_var.get()
              else 'mask' if self.show_mask_var.get() else 'before')
        state=(self.src_full is not None,found,applied,view,self.noise_level,bool(self.strokes))
        if getattr(self,'_repair_ui_state',None)==state:return
        self._repair_ui_state=state
        self._sync_actions()
        self.strokes_button.state(['!disabled' if self.strokes else 'disabled'])
        self.reset_repairs.state(['!disabled' if self.strokes or found or self.noise_level else 'disabled'])
        for mode,btn in self.view_buttons.items():
            btn.configure(style='Small.Solid.TButton' if mode==view else 'Small.Quiet.TButton')
        self.find_defects.state(['disabled' if self.src_full is None else '!disabled'])
        self.reset_defects.state(['!disabled' if found else 'disabled'])
        self.find_defects.configure(style='Panel.Flat.TButton' if found else 'Panel.Solid.TButton',
                                    text='Найти заново' if found else 'Найти дефекты')
        self.apply_defects.configure(text='Очистка применена' if applied else 'Применить очистку')
        self.defect_note.configure(style='Status.TLabel' if applied else 'Muted.TLabel')
        self.apply_defects.state(['!disabled' if found and not applied else 'disabled'])
        if applied:
            note='Очистка войдёт в экспорт.'
        elif found:
            note='Очистка пока только в предпросмотре.'
        else:
            note='Сначала найди дефекты на фото.'
        self.defect_note.configure(text=note)
        self._sync_noise_ui()

    def apply_auto(self):
        if (self.worker_busy or not self.auto_mask_enabled or self.auto_mask_full is None
                or self.approve_auto_var.get()):return
        plan=self._plan()
        def finish(result):
            self._remember()
            self.approve_auto_var.set(True)
            self._commit_render(plan,result)
            self.view_repair('after')
            self.status_var.set('Очистка применена и войдёт в экспорт. Ctrl+Z отменяет применение.')
        if self.full_repaired is not None:
            finish(self.full_repaired)
        else:
            def work(report):
                plan.adjusted(report)
                return plan.repaired(report)
            self._run('Применение очистки',work,finish,True)

    def apply_noise(self,strength=None):
        if self.worker_busy or self.src_full is None:return
        if strength is None:strength=self.noise_var.get()
        if strength and self.filtered is None and not ai_pack.ready():
            messagebox.showinfo('SCUNet',ai_pack.INSTALL_NOTE,parent=self.root)
            return
        plan=self._plan()
        if strength!=plan.noise:plan.restored=None
        plan.noise=strength
        def finish(result):
            self._remember()
            self.noise_level=strength
            self._commit_render(plan,result)
            self.view_repair('after')
            self.status_var.set(f'Шумоподавление применено на {strength}%.' if strength else
                                'Шумоподавление выключено. Остальные правки сохранены.')
        title='Смешивание с оригиналом' if plan.filtered is not None else 'Шумоподавление'
        self._run(title,plan.repaired,finish,True)

    def smart_remove(self):
        if not ai_pack.ready():
            messagebox.showinfo('LaMa',ai_pack.INSTALL_NOTE,parent=self.root)
            return
        self._clear_size()
        self.tool_var.set('Лассо')
        self.method_var.set('LaMa • ИИ')
        self._invalidate_repair()
        self.view_repair('mask')
        self.status_var.set('Обведи объект. Мазок сразу войдёт в экспорт. Нажми «После» для просмотра.')

    def _is_before(self):
        return not (self.show_repair_var.get() or self.show_mask_var.get() or self.painting)

    def _compare_original(self):
        if not (self.noise_level or self.strokes or self.auto_mask_enabled or self.glare_enabled):
            return True
        return self.tool_page.get() in ('Свет','ЧБ') or (self.tool_page.get()=='Обработка' and self.color_mode!='color')

    def view_repair(self,mode):
        if self.worker_busy:return
        self.compare=mode=='compare'
        if mode=='before':
            self.preview.cancel()
            self.status_var.set('До • исходный кадр без обработки. В экспорт войдут все применённые правки.')
        if self.compare:
            stage='коррекции света и цвета' if self._compare_original() else 'ретуши'
            self.status_var.set(f'Слева — до {stage}, справа — после. Тащи разделитель мышью.')
        self.show_mask_var.set(mode=='mask')
        self.show_repair_var.set(mode in ('after','compare'))
        self._draw_right()

    def _needs_ai(self):
        return self.noise_level or (self.method_var.get()=='LaMa • ИИ' and
                (self.auto_mask_enabled or any(s['kind'] in ('paint','lasso') for s in self.strokes)))

    def _preview_after(self,arr,auto,mask):
        # Fitted mode only grades a small copy. Full-size pixels stay reusable
        # for zoom and export, even when switching between colour and mono.
        if self.preview_repaired is not None:
            return self.preview_repaired
        size=arr.shape[1::-1]
        if self.full_repaired is not None:
            self.preview_repaired=cv2.resize(self.full_repaired,size,interpolation=cv2.INTER_AREA)
            return self.preview_repaired
        plan=self._plan()
        if self._preview_input is not None and self._preview_input.shape[:2]!=arr.shape[:2]:
            self._preview_input=None
        if plan.restored is not None or self._preview_input is not None:
            if self._preview_input is None:
                self._preview_input=cv2.resize(plan.restored,size,interpolation=cv2.INTER_AREA)
            self.preview_repaired=plan.grade(self._preview_input,lambda _:None,self._fit_after)
            if plan.restored is not None and plan.restored.shape[:2]==arr.shape[:2]:
                self.full_repaired=self.preview_repaired
            return self.preview_repaired
        if self._needs_ai() or plan.glare is not None:
            if self.active_corner is None and self.active_curve is None and not self.side_editor:
                self._prepare_zoom(True)
            return arr
        if not mask.any() and not any(s['kind'] in ('clone','heal') for s in self.strokes):
            return arr
        source=self.corrected_preview
        def work(report):
            restored=apply_repairs(source,plan.strokes,auto,plan.method,plan.radius,report)[0]
            return restored,plan.grade(restored,report)
        if plan.method=='biharmonic':
            def finish(pair):
                self._preview_input,self.preview_repaired=pair
                self._draw_right()
            self._run('Бигармоническая ретушь',work,finish)
            return arr
        self._preview_input,self.preview_repaired=work(lambda _:None)
        return self.preview_repaired

    def _before_tone(self, fitted):
        # On the Light and B&W tabs compare the same retouch on both sides.
        if fitted and self._preview_input is not None:
            return self._preview_input
        restored=self._plan().restored
        if not fitted:
            return restored if restored is not None else self.full_rect
        if restored is None:
            return self.corrected_preview
        size=self.corrected_preview.shape[1::-1]
        self._preview_input=cv2.resize(restored,size,interpolation=cv2.INTER_AREA)
        return self._preview_input

    def _render_right_array(self,arr):
        if self._is_before():return display_rgb(self.corrected_preview)
        if self.side_editor and self.side_editor.drag is not None:
            return display_rgb(arr)
        auto=self._auto_for_shape(arr.shape[:2])
        mask,_=draw_strokes(arr.shape[:2],self.strokes,auto)
        if self.show_repair_var.get() and not self.painting:
            arr=self._preview_after(arr,auto,mask)
        if self.show_mask_var.get() and mask.any():
            img=display_rgb(arr).copy()
            selected=mask>0
            img[selected]=(img[selected].astype(np.float32)*.48 +
                           np.float32([255,57,74])*.52).astype(np.uint8)
            return img
        return display_rgb(arr)

    def _draw_right(self,anchor=None):
        self._sync_repair_ui()
        self._sync_panel()
        self.remove_light.state(['!disabled' if self.light_strokes else 'disabled'])
        c=self.right_canvas;c.delete('all')
        self.preview.provisional=False
        if self.working_preview is None:
            self.right_mapping=None
            c.create_text(c.winfo_width()/2,c.winfo_height()/2,
                          text='Здесь появится результат',fill=self.palette.muted,
                          font=('Segoe UI',-15),justify='center');return
        try:
            if self.zoom_var.get()=='Вписать':
                arr=self._render_right_array(self.working_preview)
                arr=rotate_result(arr,self.rotate_count)
                if self.compare:
                    arr=arr.copy()
                    cut=round(arr.shape[1]*self.divider)
                    original=self._before_tone(True) if self._compare_original() else self.working_preview
                    before=rotate_result(display_rgb(original),self.rotate_count)
                    arr[:,:cut]=before[:,:cut]
                if not self._is_before() and self.grading.enabled() and self.grading.clip.get():
                    from grading import clipping
                    arr=clipping(arr)
                self._fit_canvas(c,arr,'right')
            else:
                # At 100%/200% paint and inspect pixels at actual export resolution.
                repaired=self.show_repair_var.get() and not self.painting
                if self.active_corner is not None or self.active_curve is not None:
                    drag_image=self.corrected_preview if self._is_before() else self.working_preview
                    self._fit_canvas(c,display_rgb(rotate_result(drag_image,self.rotate_count)),'right')
                    return
                need_before=not repaired or (self.compare and not self._compare_original())
                missing=(need_before and self.full_base is None) or (repaired and self.full_repaired is None)
                if self._is_before():
                    missing=self.full_rect is None
                if missing and (self._is_before() or not self.preview.can_crop(repaired)):
                    self._prepare_zoom(repaired,anchor)
                    return
                base=self.full_rect
                h,w=rotate_result(base,self.rotate_count).shape[:2]
                cw,ch=c.winfo_width(),c.winfo_height()
                zoom=2 if self.zoom_var.get()=='200%' else 1
                x0,y0,sx,sy,tw,th,self.zoom_center=zoom_viewport(
                    (w,h),(cw,ch),zoom,self.zoom_center,anchor)
                x,y,rw,rh=result_viewport(base.shape,(sx,sy,tw,th),self.rotate_count)
                region=np.s_[y:y+rh,x:x+rw]
                pixels=base[region] if self._is_before() else self.preview.crop(region,repaired)
                crop=display_rgb(rotate_result(pixels,self.rotate_count))
                if self.show_mask_var.get():
                    auto=self.auto_mask_full[y:y+rh,x:x+rw] if (
                        self.auto_mask_enabled and self.auto_mask_full is not None) else None
                    mask=draw_strokes_crop(base.shape[:2],(x,y,rw,rh),self.strokes,auto)
                    mask=rotate_result(mask,self.rotate_count)
                    if mask.any():
                        crop=crop.copy()
                        selected=mask>0
                        crop[selected]=(crop[selected].astype(np.float32)*.48+
                                        np.float32([255,57,74])*.52).astype(np.uint8)
                if self.compare:
                    cut=round(tw*self.divider)
                    crop=crop.copy()
                    original=(self._before_tone(False)[region] if self._compare_original()
                              else self.preview.crop(region,False))
                    before=display_rgb(rotate_result(original,self.rotate_count))
                    crop[:,:cut]=before[:,:cut]
                if not self._is_before() and self.grading.enabled() and self.grading.clip.get():
                    from grading import clipping
                    crop=clipping(crop)
                dw,dh=tw*zoom,th*zoom
                out=ImageTk.PhotoImage(Image.fromarray(crop).resize((dw,dh),Image.Resampling.NEAREST),master=self.root)
                c.create_image(x0,y0,anchor='nw',image=out)
                self.right_image=out
                if self.preview.provisional:
                    badge=c.create_text(18,16,text='Предпросмотр • уточняю…',anchor='nw',
                                        fill=self.palette.ink,font=(self.root.medium,-12))
                    left,top,right,bottom=c.bbox(badge)
                    bg=c.create_rectangle(left-7,top-4,right+7,bottom+4,
                                          fill=self.palette.bg,outline=self.palette.line)
                    c.tag_lower(bg,badge)
                self.right_mapping=(x0,y0,float(zoom),sx,sy,w,h)
            if self.grading.enabled():
                self.grading.draw()
            if self.compare and self.right_mapping is not None:
                x0,y0=self.right_mapping[:2]
                px=x0+round(self.right_image.width()*self.divider)
                end=y0+self.right_image.height()
                c.create_line(px,y0,px,end,fill='white',width=2)
                cy=(y0+end)//2
                c.create_oval(px-12,cy-12,px+12,cy+12,fill=ACCENT,outline='white')
                c.create_text(px,cy,text='↔',fill='white')
            elif self.clone_anchor is not None and self.right_mapping is not None and self.tool_var.get() in ('Штамп','Лечение'):
                mp=self.right_mapping
                x0,y0,s,ox,oy,w,h=mp
                ax,ay=rotate_point(self.clone_anchor,self.rotate_count)
                px=x0+(ax*(w-1)-ox)*s
                py=y0+(ay*(h-1)-oy)*s
                c.create_line(px-9,py,px+9,py,fill='#63edb4',width=2)
                c.create_line(px,py-9,px,py+9,fill='#63edb4',width=2)
        except Exception as exc:
            self.status_var.set(f'Ошибка предпросмотра: {exc}')

    def _wheel_zoom(self,e,direction=None):
        if self.right_mapping is None or self.worker_busy or self.painting or self.sliding:return
        choices=('Вписать','100%','200%')
        at=choices.index(self.zoom_var.get())
        delta=direction if direction is not None else e.delta
        if not delta:return
        target=at+(1 if delta>0 else -1)
        if not 0<=target<len(choices):return
        size=self.right_image.width(),self.right_image.height()
        anchor=zoom_anchor(self.right_mapping,size,(e.x,e.y),at==0) if target else None
        self.zoom_var.set(choices[target])
        self._draw_right(anchor)
        return 'break'

    def _pan_begin(self,e):
        self.pan_start=(e.x,e.y);self.pan_center_start=tuple(self.zoom_center)

    def _pan_drag(self,e):
        if self.pan_start is None or self.zoom_var.get()=='Вписать' or self.right_mapping is None:return
        s=self.right_mapping[2];w,h=self.right_mapping[5:]
        self.zoom_center=[float(np.clip(self.pan_center_start[0]-(e.x-self.pan_start[0])/s/w,0,1)),
                          float(np.clip(self.pan_center_start[1]-(e.y-self.pan_start[1])/s/h,0,1))]
        self._draw_right()

    def _set_source(self,e):
        if self.tool_page.get()=='Свет':return 'break'
        if self.right_mapping is None or self.worker_busy:return
        p=self._normalized(self.right_mapping,e.x,e.y)
        if p is None:return
        self.clone_anchor=p
        if self.tool_var.get() not in ('Штамп','Лечение'):
            self.tool_var.set('Штамп')
        self.status_var.set('Источник выбран. Рисуй левой кнопкой по повреждению.')
        self._draw_right()
        return 'break'

    def _brush_cursor(self,e):
        c=self.right_canvas
        c.delete('brush')
        if self.right_mapping is None or self.worker_busy or self.compare:return
        if self._normalized(self.right_mapping,e.x,e.y) is None:return
        _,_,scale,_,_,w,h=self.right_mapping
        radius=max(2,round(self.brush_size.get()*scale*min(w,h)/min(self._full_size())))
        if self.tool_page.get()=='Свет':
            if not self.light_brush.get():return
            radius=max(2,round(self.light_radius.get()*.01*scale*min(w,h)))
        elif self.tool_var.get()=='Лассо':radius=3
        for r,color in ((radius+1,'#171717'),(radius,'white')):
            c.create_oval(e.x-r,e.y-r,e.x+r,e.y+r,outline=color,tags='brush')

    def _slide(self,e):
        self.divider=float(np.clip((e.x-self.right_mapping[0])/self.right_image.width(),0,1))
        self._draw_right()

    def _paint_start(self,e):
        if self.worker_busy:return
        if self.grading.enabled():
            if self.grading.picker and self.right_mapping and self.corrected_preview is not None:
                point=self._normalized(self.right_mapping,e.x,e.y)
                if point is not None:self.grading.sample(point)
                return
            if not self.compare:return
        if self.compare and self.right_mapping:
            self.sliding=True
            self._slide(e)
            return
        if self.working_preview is None or self.right_mapping is None:return
        p=self._normalized(self.right_mapping,e.x,e.y)
        if p is None:return
        if self.tool_page.get()=='Свет':
            if not self.light_brush.get():
                self.status_var.set('Для точечной коррекции включи «Кисть света».')
                return
            if e.num!=1 and not self.light_strokes:return
            self._remember()
            self.light_strokes.append(dict(points=[p],radius=self.light_radius.get()*.01,
                light=self.light_amount.get(),detail=self.light_detail.get(),erase=e.num!=1))
            self.painting=True
            self.paint_kind='light'
            self._brush_cursor(e)
            return
        if e.state&0x0001 and e.num==1:return self._set_source(e)
        kind={'Штамп':'clone','Лечение':'heal','Лассо':'lasso','Ластик':'erase'}.get(self.tool_var.get(),'paint')
        if e.num!=1:kind='erase'
        if kind in ('clone','heal') and self.clone_anchor is None:
            self.status_var.set('Сначала укажи источник на снимке через Alt + ЛКМ.')
            return
        self.show_mask_var.set(kind not in ('clone','heal'))
        self.show_repair_var.set(False)
        self._remember()
        w,h=self._full_size()
        radius=self.brush_size.get()/min(w,h)
        stroke={'kind':kind,'points':[p],'radius':radius}
        if kind in ('clone','heal'):
            stroke['source']=self.clone_anchor[:]
            stroke['feather']=self.feather_var.get()/100
        self.strokes.append(stroke)
        self.painting=True;self.paint_kind=kind
        self._invalidate_repair();self._draw_right()

    def _paint_move(self,e):
        if self.sliding:return self._slide(e)
        layer=self.light_strokes if self.paint_kind=='light' else self.strokes
        if not self.painting or not layer or self.right_mapping is None:return
        p=self._normalized(self.right_mapping,e.x,e.y)
        if p is None:return
        last=layer[-1]['points'][-1]
        if np.linalg.norm((np.asarray(last)-p)*self._full_size())<.5:return
        layer[-1]['points'].append(p)
        self._invalidate_repair()
        if self.paint_kind in ('clone','heal','lasso','light'):
            x0,y0,s,ox,oy,w,h=self.right_mapping
            lx,ly=rotate_point(last,self.rotate_count)
            self.right_canvas.create_line(x0+(lx*(w-1)-ox)*s,y0+(ly*(h-1)-oy)*s,
                                          e.x,e.y,fill=ACCENT,width=2)
        else:
            self._draw_right()
        self._brush_cursor(e)

    def _paint_finish(self,e):
        self.sliding=False
        if self.painting:
            self.painting=False
            if self.paint_kind=='light':
                self.status_var.set('Кисть света применена. Ctrl+Z отменит мазок.')
                self._tone_changed()
                return
            if self.paint_kind=='lasso' and len(self.strokes[-1]['points'])<3:
                self.strokes.pop()
                self.undo_stack.pop()
                self._sync_actions()
                self.status_var.set('Лассо • обведи участок с зажатой левой кнопкой.')
            elif self.paint_kind in ('clone','heal'):
                self.show_repair_var.set(True)
            else:
                self.status_var.set('Маска готова. Нажми «После» для просмотра результата.')
            self._invalidate_repair()
            self._draw_right()

    def auto_scratch(self):
        if self.src_full is None or self.worker_busy:return
        plan=self._plan()
        sensitivity=self.sensitivity_var.get()
        protect={'Глаза и рот':'features','Всё лицо':True,'Выкл.':False}[self.protect_var.get()]
        options=(self.lines_var.get(),self.dust_var.get(),self.ai_lines_var.get(),protect)
        def work(report):
            base=plan.original(report)
            mask,faces=restoration.propose(base,sensitivity,*options,report)
            return mask,int(np.count_nonzero(mask)),faces
        def finish(result):
            self._remember()
            self.full_rect,self.full_base=plan.rect,plan.base
            self.auto_mask_full,count,faces=result
            if not count:
                self.auto_mask_full=None
            if count and options[0] and options[2] and self.method_var.get()=='Telea':self.method_var.set('LaMa • ИИ')
            self.compare=False
            self.mask_id=None
            self.auto_mask_enabled=bool(count)
            self.approve_auto_var.set(False)
            self._invalidate_repair()
            self.show_mask_var.set(True)
            self.show_repair_var.set(False)
            self._draw_right()
            note=f'Защищено лиц {faces}. ' if faces is not None else ''
            if count:
                self.status_var.set(f'{note}Проверь маску и нажми «Применить очистку». ПКМ стирает ошибки.')
            else:
                self.status_var.set('Дефекты не найдены. Попробуй увеличить чувствительность.')
        self._run('Поиск дефектов',work,finish,True)

    def clear_auto(self):
        if not self.auto_mask_enabled:return
        self._remember();self.auto_mask_enabled=False
        self.auto_mask_full=None;self.approve_auto_var.set(False);self._invalidate_repair()
        self._draw_right()
        self.status_var.set('Очистка сброшена. Ручные мазки и шумоподавление сохранены.')

    def next_repair_method(self):
        if self.worker_busy or self.src_full is None:return
        methods=list(retouch.METHODS)
        start=methods.index(self.method_var.get())
        for name in methods[start+1:]+methods[:start]:
            if retouch.METHODS[name]=='lama' and not ai_pack.ready():continue
            if name=='Бигармоника' and not retouch.available():continue
            self._remember()
            self.method_var.set(name)
            self._repair_changed()
            break

    def manage_strokes(self):
        if self.worker_busy:return
        if not self.strokes:
            self.status_var.set('Ручных мазков пока нет.')
            return
        dialog=tk.Toplevel(self.root)
        dialog.title('Ручная ретушь')
        dialog.transient(self.root)
        dialog.grab_set()
        panel=ttk.Frame(dialog,padding=10)
        panel.pack(fill='both',expand=True)
        edits=tk.Listbox(panel,background=self.palette.well,foreground=self.palette.ink,
                         width=41,height=12,selectmode='extended',exportselection=False)
        edits.pack(fill='both',expand=True)
        labels={'clone':'Штамп','heal':'Лечение','lasso':'Лассо','erase':'Ластик','paint':'Кисть'}
        for i,stroke in enumerate(self.strokes,1):
            a,b=rotate_point((stroke.get('points') or [[0,0]])[0],self.rotate_count)
            edits.insert('end',f'{i:03}   {labels[stroke["kind"]]}   •   {a:.0%}, {b:.0%}')
        edits.selection_set('end')
        edits.see('end')
        def remove_selected():
            ids=set(edits.curselection())
            if not ids:return
            dialog.destroy()
            self._remember()
            self.strokes=[s for i,s in enumerate(self.strokes) if i not in ids]
            self._invalidate_repair()
            self.view_repair('mask')
        ttk.Button(panel,text='Убрать выбранные мазки',command=remove_selected,
                   style='Flat.TButton').pack(fill='x',pady=(8,0))

    def clear_repairs(self):
        if not self.strokes and not self.auto_mask_enabled and not self.noise_level:return
        if not messagebox.askyesno('Очистить ретушь','Удалить все штрихи, автомаску и шумоподавление?',parent=self.root):return
        self._remember();self.strokes=[];self.auto_mask_full=None;self.auto_mask_enabled=False
        self.noise_level=0
        self._stages=None
        self.clone_anchor=None
        self.approve_auto_var.set(False)
        self._invalidate_repair();self._draw_right()

    def _toggle_glare(self):
        if self.glare_var.get() and self.glare_aligned is None:
            self.glare_var.set(False)
            self.status_var.set('Сначала добавь второй кадр той же бумажной фотографии.')
            return
        self._remember()
        self.glare_enabled=self.glare_var.get()
        self.preview.cancel()
        self._stages=self._preview_input=self.full_base=self.full_repaired=self.preview_repaired=None
        self._draw_right()

    def add_glare_photo(self):
        if self.src_full is None:return
        path=filedialog.askopenfilename(parent=self.root,title='Второй кадр той же фотографии без блика',
            filetypes=[('Изображения','*.jpg *.jpeg *.png *.tif *.tiff *.webp'),('Все файлы','*.*')])
        if not path:return
        plan=self._plan()
        def work(report):
            img=load_rgb(path)
            report('Поиск контуров второго кадра…')
            small,scale=fit_image(img,1900)
            candidates=photo_quad_candidates(small,maximum=1)
            best=candidates[0] if candidates else None
            if best is None or best.evidence<.21 or best.score<1.18:
                raise ValueError('Не удалось уверенно определить границы второго фото.')
            h,w=img.shape[:2];ph,pw=small.shape[:2]
            factor=np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])
            q=best.corners*factor
            curves=best.curves*factor if best.curves is not None else None
            alternate=rectify(img,q,plan.ratio,curves=curves)
            base=plan.geometry(report)
            report('Совмещение кадров и поиск бликов…')
            aligned,mask,quality=find_glare_replacements(base,alternate)
            return aligned,mask,quality,int(np.count_nonzero(mask))
        def finish(result):
            aligned,mask,quality,amount=result
            if amount==0:
                messagebox.showinfo('Блики','Уверенных различий для замены бликов не обнаружено.',parent=self.root)
                return
            if not messagebox.askyesno('Проверка совмещения',
                f'Совмещение: {quality:.2f}. Кандидатов на блики: {amount:,} пикселей.\n\n'
                'Попробовать замену этих участков реальными пикселями второго кадра? '
                'Проверь результат при увеличении 100% перед экспортом.',parent=self.root):return
            self._remember()
            self.glare_aligned=aligned
            self.glare_mask=mask
            self.glare_quality=quality
            self.glare_enabled=True
            self.glare_var.set(True)
            self.glare_second_path=str(Path(path).resolve())
            self._stages=self._preview_input=self.full_base=self.full_repaired=self.preview_repaired=None
            self._draw_right()
            self.status_var.set(f'Второй кадр подключён (совмещение {quality:.2f}). '
                                'Сверь области бликов на 100%: автоматическая замена может ошибаться.')
        self._run('Второй кадр',work,finish)

    def _project_data(self,project_path,encode=True,review=False):
        if self.source_path is None:raise ValueError('Нет открытого снимка.')
        src_path=Path(self.source_path)
        source=app_paths.project_reference(src_path,project_path)
        h,w=self.src_work.shape[:2]
        q=self.quad.astype(np.float64);q[:,0]/=w;q[:,1]/=h
        # The selected print stays at the top level for existing v2 readers.
        def portable(edits):
            return {k:v for k,v in edits.items() if review or k!='_glare'}
        frames=[]
        for i,item in enumerate(self._scan_frames()):
            entry=dict(quad=(item.corners/[w,h]).tolist(),turns=self.result_turns.get(i,0),
                       curves=None if item.curves is None else (item.curves/[w,h]).tolist())
            if i!=self.candidate_index and i in self.scan_edits:
                entry['edits']=portable(self.scan_edits[i])
            frames.append(entry)
        data={
            'version':2,'source':source,'rotate':self.legacy_rotation,
            'result_turns':self.rotate_count,'quad_normalized':q.tolist(),
            'scan_index':self.candidate_index if self._is_scan() else 0,'scan_frames':frames,
            'curves_normalized':(self.curves.astype(np.float64)/[w,h]).tolist() if self.curves is not None else None,
            **portable(self._edits()),
            '_note':'All brush coordinates are normalized; originals are never modified.'
        }
        if encode:encode_masks(data,lambda _:None)
        return data

    def save_project_dialog(self):
        if self.worker_busy:return
        if self.src_full is None:return
        default=Path(self.source_path).stem+'.photorect.json'
        path=filedialog.asksaveasfilename(parent=self.root,title='Сохранить проект (без пикселей)',
                    initialfile=Path(self.project_path).name if self.project_path else default,
                    defaultextension='.photorect.json',filetypes=[('Проект PhotoRect','*.photorect.json')])
        if not path:return
        if Path(path).resolve()==Path(self.source_path).resolve():
            messagebox.showerror('Проект','Нельзя перезаписать исходник.',parent=self.root)
            return
        data=self._project_data(path,encode=False)
        def work(report):
            encode_masks(data,report)
            save_project(path,data)
        def finish(_):
            self.project_path=path
            self.status_var.set(f'Проект сохранён • {Path(path).name}')
        self._run('Сохранение проекта',work,finish)

    def open_project_dialog(self):
        if self.worker_busy:return
        path=filedialog.askopenfilename(parent=self.root,title='Открыть PhotoRect-проект',
              filetypes=[('Проекты PhotoRect','*.photorect.json'),('JSON','*.json')])
        if path:self.load_project_file(path)

    def load_project_file(self,path):
        if self.worker_busy:return
        self.folder.flush_then(lambda:self._open_project(path))

    def _open_project(self,path):
        def read(data):
            original=app_paths.resolve_reference(path,data['source'])
            if not original.exists():
                replacement=filedialog.askopenfilename(parent=self.root,title='Укажи исходное фото для проекта')
                if not replacement:return
                original=Path(replacement)
            def work(report):
                return read_source(original,report,data)
            self._run('Открытие проекта',work,lambda result:install(data,original,result))

        def install(data,original,result):
            self.folder.detach()
            self._install_project(path,data,original,result)
            self._recompute_preview()
            self.recovery.reset()
        self._run('Чтение проекта',lambda report:load_project(path),read)

    def restore_proposals(self,data):
        from folder_review import unpack_candidates
        proposals=unpack_candidates(data.get('review_candidates',[]))
        if self._is_scan():
            for item,old in zip(self.border_candidates,proposals):
                item.original=old.original
        elif proposals:
            self.border_candidates=proposals
            self.candidate_index=data['review_candidate']

    def _install_project(self,path,data,original,result):
        src,small,(q,curves,frames,index)=result
        self._install_source(original,src,small)
        # v2 projects from earlier versions store frames relative to a
        # previously rotated source. New rotations affect the result only.
        self.legacy_rotation=int(data.get('rotate',0))%4
        self.result_turns={i:int(frame.get('turns',0))%4 for i,frame in enumerate(data.get('scan_frames',[]))}
        if not frames:self.result_turns[-1]=int(data.get('result_turns',0))%4
        self.quad=q;self.curves=curves
        self.border_candidates=frames;self.candidate_index=index
        self.manual_active=False;self.manual_points=[]
        self.scan_edits={i:f['edits'] for i,f in enumerate(data.get('scan_frames',[]))
                         if i!=index and 'edits' in f}
        self.project_path=str(path)
        self._apply_edits(data)

        method=self.method_var.get()
        if method=='Бигармоника' and not retouch.available():
            self.status_var.set(retouch.INSTALL_NOTE)
        else:
            self.status_var.set('Проект открыт. При необходимости добавь второй кадр для бликов заново.')

    def _clear_size(self):
        if self._packed_export is not None:
            self._packed_export=None
            self.size_button.configure(text='Размер')

    def _configure_formats(self):
        # A temporary PNG fallback for a 16-bit scan must not change the user's preference.
        self._setting_format=True
        try:
            mode=self.preferred_mode
            quality=self.quality_var.get()
            high_depth=self.src_full is not None and self.src_full.dtype==np.uint16
            values=[]
            if not high_depth:
                presets=sorted(set((*studio_ui.JPEG_PRESETS,quality)))
                values=[studio_ui.format_title('jpeg',q) for q in presets]
            elif mode in ('webp','jpeg'):
                mode='png'
            values.extend(label for name,(label,_) in FORMATS.items()
                          if name!='jpeg' and not (high_depth and name=='webp'))
            self.format_box.configure(values=values)
            self.format_var.set(studio_ui.format_title(mode,quality))
            if mode=='jpeg':
                self.quality_scale.pack(side='right',before=self.format_box,padx=(6,0))
            else:
                self.quality_scale.pack_forget()
            self._clear_size()
        finally:
            self._setting_format=False

    def _persist_format(self):
        self._pref_job=None
        try:
            studio_ui.remember_export(self.preferred_mode,self.quality_var.get())
        except OSError:
            self.status_var.set('Настройки экспорта действуют до закрытия программы.')

    def _quality_changed(self,*args):
        if not self._setting_format:
            self.format_var.set(studio_ui.format_title('jpeg',self.quality_var.get()))

    def _format_hint(self,*args):
        if self._setting_format:return
        label=self.format_var.get()
        self._setting_format=True
        try:
            if label.startswith('JPEG ') and label[5:].isdigit():
                self.preferred_mode='jpeg'
                self.quality_var.set(int(label[5:]))
            else:
                self.preferred_mode=next(k for k,v in FORMATS.items() if v[0]==label)
        finally:
            self._setting_format=False
        self._configure_formats()
        if self._pref_job is not None:self.root.after_cancel(self._pref_job)
        self._pref_job=self.root.after(300,self._persist_format)
        if self.preferred_mode=='lossless':
            self.status_var.set('JPEG SOF3 сохраняет все пиксели. Некоторые просмотрщики его не открывают.')
        elif self.preferred_mode=='jpeg':
            self.status_var.set(f'{self.format_var.get()}  •  4:4:4  •  сжатие с потерями. Нажми «Размер» для расчёта.')
        else:
            self.status_var.set(self.format_var.get())

    def _format(self):
        label=self.format_var.get()
        mode='jpeg' if label==studio_ui.format_title('jpeg',self.quality_var.get()) else next(
            k for k,v in FORMATS.items() if v[0]==label)
        if mode in ('jpeg','webp') and self.src_full.dtype==np.uint16:
            raise ValueError('Для 16 бит выбери PNG, TIFF или JPEG без потерь.')
        return mode,FORMATS[mode][1]

    def recover_faded(self):
        if self.worker_busy or self.src_full is None:return
        self._remember()
        self.fade_var.set(84)
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self._tone_changed()
        self.status_var.set('Восстановлен диапазон яркости. Настрой силу ползунком или нажми Ctrl+Z.')

    def _set_face_levels(self,levels):
        if self.face_levels and not levels:self.face_strength.set(0)
        self.face_levels=levels
        self._sync_panel()
        self.face_scale.configure(state='disabled' if levels else 'normal')
        count=sum(bool(row[2]) for row in levels)
        self.face_button.configure(text=f'Выбрано лиц  {count} из {len(levels)}' if levels else 'Выбрать лица')

    def choose_faces(self):
        if self.worker_busy or self.src_full is None:return
        if not ai_pack.ready():
            messagebox.showinfo('Лица',ai_pack.INSTALL_NOTE,parent=self.root)
            return
        turns=self.rotate_count
        plan=self._plan(export=True)
        settings=self.face_levels or self.face_strength.get()
        def detect(report):
            image=rotate_result(plan.adjusted(report),turns)
            faces=sorted(restoration.find_faces(image,report),key=lambda face:face[0])
            h,w=image.shape[:2]
            levels=restoration.face_levels(faces,image.shape,settings)
            items=[]
            for face,amount in zip(faces,levels):
                x,y,fw,fh=face[:4]
                u,v=x+fw*.5,y+fh*.5
                radius=max(fw,fh)*.72
                crop=image[max(0,int(v-radius)):min(h,int(v+radius)),
                           max(0,int(u-radius)):min(w,int(u+radius))]
                if crop.size:
                    thumb=cv2.resize(display_rgb(crop),(86,86),interpolation=cv2.INTER_AREA)
                    items.append((float(np.clip(u/w,0,1)),float(np.clip(v/h,0,1)),thumb,amount))
            return items
        def show(items):
            if not items:
                self.status_var.set('Лица не найдены. Проверь ориентацию и рамку.')
                return
            studio_ui.face_dialog(self,items)
        self._run('Поиск лиц',detect,show,True)

    def finish_copy(self):
        if self.worker_busy or self.src_full is None:return
        options=finish_options(self._edits())
        if not any(options):
            self.status_var.set('Выбери улучшение для ИИ-копии или экспортируй фото обычной кнопкой.')
            return
        if not ai_pack.ready():
            messagebox.showinfo('Финиш',ai_pack.INSTALL_NOTE,parent=self.root)
            return
        missing=ai_pack.missing_extras(options.models())
        if missing and not messagebox.askokcancel('Дополнительные модели',
             'Загрузить модели '+', '.join(missing)+' и их зависимости? До 1,5 ГБ. Фото останется на компьютере.',
             parent=self.root):return
        plan=self._plan(export=True)
        turns=self.rotate_count
        cached=self.full_repaired if (not self.auto_mask_enabled or self.approve_auto_var.get()) else None
        def work(report):
            base=cached if cached is not None else plan.repaired(report)
            base=rotate_result(base,turns)
            before=display_rgb(fit_image(base,760)[0])
            result=restoration.finish_image(base,*options,report)
            preview=display_rgb(fit_image(result,760)[0])
            return result,preview,before
        def finish(pair):
            if cached is None:self._cache_export(plan)
            image,preview,before=pair
            h,w=image.shape[:2]
            dialog=tk.Toplevel(self.root)
            dialog.title(f'ИИ-копия • {w} × {h}')
            dialog.transient(self.root)
            dialog.grab_set()
            dialog.configure(background=self.palette.bg)
            footer=ttk.Frame(dialog,padding=8)
            footer.pack(side='bottom',fill='x')
            limit=max(240,min(760,self.root.winfo_screenheight()-200,self.root.winfo_screenwidth()-120))
            photo=ImageTk.PhotoImage(Image.fromarray(fit_image(preview,limit)[0]),master=dialog)
            view=ttk.Label(dialog,image=photo)
            view.image=photo
            view.pack()
            original=ImageTk.PhotoImage(Image.fromarray(before).resize((photo.width(),photo.height())),master=dialog)
            compare=tk.BooleanVar(master=dialog)
            ttk.Checkbutton(footer,text='До ИИ',variable=compare,
                            command=lambda:view.configure(image=original if compare.get() else photo)
                            ).pack(side='left',padx=6)
            def save():
                mode,_=self._format()
                quality=self.quality_var.get()
                name=Path(self.source_path).stem+'_AI'
                dialog.destroy()
                self._run('Подготовка ИИ-копии',lambda report:encode_image(image,mode,quality,source=self.source_path,turns=turns+self.legacy_rotation),
                          lambda packed:self._offer_export(name,mode,quality,packed,(h,w)))
            ttk.Button(footer,text='Закрыть',style='Quiet.TButton',command=dialog.destroy).pack(side='left')
            ttk.Button(footer,text='Сохранить копию',style='Flat.TButton',command=save).pack(side='right')
        self._run('ИИ-копия',work,finish,True)

    def _offer_export(self,name,mode,quality,packed,shape):
        h,w=shape
        ext=FORMATS[mode][1]
        pattern={'.jpg':'*.jpg *.jpeg','.tif':'*.tif *.tiff'}.get(ext,'*'+ext)
        label=studio_ui.format_title(mode,quality)
        details=f'{label}  •  {w} × {h}  •  {studio_ui.size_text(len(packed))}'
        self.status_var.set(details)
        path=filedialog.asksaveasfilename(parent=self.root,title='Сохранить  •  '+details,
              defaultextension=ext,initialfile=name+ext,filetypes=[(label,pattern)])
        if not path:return
        if Path(path).resolve()==Path(self.source_path).resolve():
            messagebox.showerror('Экспорт','Нельзя перезаписывать исходный файл.',parent=self.root)
            return
        def finish(_):
            self._clear_size()
            self.status_var.set(f'Сохранено  •  {details}  •  {Path(path).name}')
        self._run('Запись файла',lambda report:save_encoded(path,packed,mode),finish)

    def save_image(self,archive=False,measure=False):
        if self.src_full is None or self.worker_busy:return
        try:
            mode,_=self._format()
            quality=self.quality_var.get()
            plan=self._plan(export=True)
            cached=self.full_repaired if not self.auto_mask_enabled or self.approve_auto_var.get() else None
            turns=self.rotate_count
            number=f'_{self.candidate_index+1:02d}' if self._is_scan() else ''
            name=Path(self.source_path).stem+number+('_архивный' if archive else '_восстановлено')
            if mode=='lossless':name+='_lossless'
        except Exception as exc:
            messagebox.showerror('Экспорт',str(exc),parent=self.root)
            return
        def work(report):
            image=plan.geometry(report) if archive else (cached if cached is not None else plan.repaired(report))
            image=rotate_result(image,turns)
            report('Сжатие • '+studio_ui.format_title(mode,quality)+'…')
            packed=encode_image(image,mode,quality,source=self.source_path,turns=turns+self.legacy_rotation)
            report('Размер • '+studio_ui.size_text(len(packed)))
            return packed,image.shape[:2]
        def finish(result):
            packed,(h,w)=result
            if not archive and cached is None:self._cache_export(plan)
            if measure:
                self._packed_export=result
                size=studio_ui.size_text(len(packed))
                self.size_button.configure(text=size)
                count=f'{len(packed):,}'.replace(',', ' ')
                self.status_var.set(f'{studio_ui.format_title(mode,quality)}  •  {w} × {h}  •  {size}  •  {count} байт')
                return
            self._offer_export(name,mode,quality,packed,(h,w))
        if not archive and self._packed_export is not None:
            finish(self._packed_export)
            return
        self._run('Расчёт размера' if measure else 'Подготовка экспорта',work,finish,
                  not archive and (plan.noise>0 or plan.method=='lama'))

    def save_scan(self):
        if self.worker_busy or not self._is_scan():return
        try:
            mode,ext=self._format()
        except ValueError as exc:
            messagebox.showerror('Экспорт',str(exc),parent=self.root)
            return
        edits={**self.scan_edits,self.candidate_index:self._edits()}
        frames=self._scan_frames()
        n=len(frames)
        choices=[finish_options(edits.get(i,{})) for i in range(n)]
        extras={model for options in choices for model in options.models()}
        if extras:
            if not ai_pack.ready():
                messagebox.showinfo('Финиш',ai_pack.INSTALL_NOTE,parent=self.root)
                return
            missing=ai_pack.missing_extras(extras)
            if missing and not messagebox.askokcancel('Дополнительные модели',
                 'Загрузить модели '+', '.join(missing)+' для выбранных фото? До 1,5 ГБ.',parent=self.root):
                return
        folder=filedialog.askdirectory(parent=self.root,title=f'Экспорт {n} фото с индивидуальными правками')
        if not folder:return
        src=self.src_full
        h,w=src.shape[:2]
        ph,pw=self.src_work.shape[:2]
        factor=np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])
        stem=Path(self.source_path).stem
        active=self.candidate_index
        active_plan=self._plan(export=True)
        turns=self.result_turns.copy()
        quality=self.quality_var.get()
        def work(report):
            total=0
            for i,frame in enumerate(frames):
                def stage(note):
                    report(f'Фото {i+1} из {n} • {note}')
                stage('Обработка…')
                try:
                    image=render_frame(src,frame,factor,turns.get(i,0),edits.get(i,{}),stage,
                                       active_plan=active_plan if i==active else None)
                    stage('Сохранение…')
                    name=f'{stem}_{i+1:02d}'
                    path=Path(folder)/(name+ext)
                    suffix=1
                    while path.exists():
                        suffix+=1
                        path=Path(folder)/f'{name}_{suffix}{ext}'
                    total+=export_image(path,image,mode,quality,source=self.source_path,turns=turns.get(i,0)+self.legacy_rotation)
                    del image
                except ai_pack.Cancelled:
                    raise
                except Exception as exc:
                    raise ValueError(f'Фото №{i+1}. {exc}\nСохранено {i} из {n}.') from exc
            return total
        def finish(total):
            self.status_var.set(f'Сохранено {n} фото с правками • {studio_ui.size_text(total)} • {folder}')
        self._run('Экспорт скана',work,finish,True)


def main():
    root=TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    PhotoRectApp(root)
    root.mainloop()


if __name__=='__main__':
    main()
