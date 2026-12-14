"""PhotoRect GUI: archival photo rectification with user-approved repairs."""
from __future__ import annotations

import copy
from dataclasses import replace
import base64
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
    load_project, load_rgb, rectify, save_project, suggest_scratch_mask,
    straight_curves, is_valid_curves,
)

from version import VERSION
import studio_ui
import retouch
from studio_ui import RED, ACCENT
from photo_jobs import RenderPlan, read_source
from border_detector import QuadProposal
from scan_edges import review_print
from edge_review import SideEditor
from angle_hint import draw_angle, loupe_position
from photo_core import FORMATS, export_image, output_size, rotate_result, rotate_point, result_viewport

RATIOS = {
    'По контуру': None, '10×15 вертикально': 2/3, '10×15 горизонтально': 3/2,
    '3:4': 3/4, '4:3': 4/3, '1:1': 1, 'Свои пропорции': 'custom'
}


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
        self.scan_strokes = {}
        self.side_editor = None
        self.edge_cycles = {}
        self.candidate_index = 0
        self.manual_active = False
        self.manual_points = []
        self.corrected_preview = None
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
        self.gray_var = tk.BooleanVar(value=False)
        self.contrast_var = tk.IntVar(value=100)
        self.brightness_var = tk.IntVar(value=0)
        self.illumination_var = tk.IntVar(value=0)
        self.zoom_var = tk.StringVar(value='Вписать')
        self.tool_var = tk.StringVar(value='Трещины')
        self.brush_size = tk.IntVar(value=8)
        self.sensitivity_var = tk.IntVar(value=50)
        self.method_var = tk.StringVar(value='Telea')
        self.radius_var = tk.DoubleVar(value=2.2)
        self.show_mask_var = tk.BooleanVar(value=True)
        self.show_repair_var = tk.BooleanVar(value=False)
        self.approve_auto_var = tk.BooleanVar(value=False)
        self.glare_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar(value='Открыть фото   Ctrl+O       Экспорт   Ctrl+S       Отменить   Ctrl+Z')

        self._build()
        self.format_var.trace_add("write",self._format_hint)
        self._enable_drop()
        root.bind('<Control-o>',lambda e:self.open_dialog())
        root.bind('<Control-s>',lambda e:self.save_image())
        root.bind('<Control-Shift-S>',lambda e:self.save_project_dialog())
        root.bind('<Control-z>',lambda e:self.undo())
        root.bind('<Escape>',lambda e:self.side_action('cancel'))
        root.bind('<Return>',lambda e:self.side_action('accept'))
        root.after(150,self._draw_both)

    def _build(self):
        studio_ui.build(self,RATIOS)
        self.left_canvas.bind('<Configure>',lambda e:self._schedule_render())
        self.right_canvas.bind('<Configure>',lambda e:self._schedule_render())
        self.left_canvas.bind('<ButtonPress-1>',self._corner_start)
        self.left_canvas.bind('<B1-Motion>',self._corner_drag)
        self.left_canvas.bind('<ButtonRelease-1>',self._corner_finish)
        self.left_canvas.bind('<Motion>',self._left_hover)
        self.left_canvas.bind('<Button-3>',lambda e:self.side_action('back'))
        self.left_canvas.bind('<Leave>',lambda e:self.left_canvas.delete('loupe'))
        self.right_canvas.bind('<ButtonPress-1>',self._paint_start)
        self.right_canvas.bind('<B1-Motion>',self._paint_move)
        self.right_canvas.bind('<ButtonRelease-1>',self._paint_finish)
        self.right_canvas.bind('<ButtonPress-3>',self._paint_start)
        self.right_canvas.bind('<B3-Motion>',self._paint_move)
        self.right_canvas.bind('<ButtonRelease-3>',self._paint_finish)
        self.right_canvas.bind('<ButtonPress-2>',self._pan_begin)
        self.right_canvas.bind('<B2-Motion>',self._pan_drag)
        self.right_canvas.bind('<MouseWheel>',self._wheel_zoom)
        self.right_canvas.bind('<Button-4>',lambda e:self._wheel_zoom(e,1))
        self.right_canvas.bind('<Button-5>',lambda e:self._wheel_zoom(e,-1))

        self.root.protocol('WM_DELETE_WINDOW',self._close)

    def _close(self):
        if self.worker_busy:
            self.status_var.set('Дождись завершения операции перед закрытием.')
            return
        self.root.destroy()

    def _run(self, title, work, finish):
        """Serialize jobs. Only the UI poller touches Tk or commits results."""
        if self.worker_busy:return
        self.worker_busy=True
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
                result=work(lambda text:messages.put(('stage',text)))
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
                self.progress.stop()
                self.progress.pack_forget()
                self.elapsed.pack_forget()
                self.root.tk.call('tk','busy','forget',self.content)
                self.status_label.configure(foreground=self.palette.muted)
                self.status_var.set('Готово')
                try:
                    if kind=='error':raise ValueError(value)
                    finish(value)
                except Exception as exc:
                    self.status_var.set('Операция не завершена.')
                    messagebox.showerror(title,str(exc),parent=self.root)
                return
            self.root.after(35,poll)
        threading.Thread(target=worker,daemon=True).start()
        self.root.after(30,poll)

    def _plan(self,export=False):
        mask=self.auto_mask_full if self.auto_mask_enabled else None
        if export and not self.approve_auto_var.get():mask=None
        glare=(self.glare_aligned,self.glare_mask) if self.glare_enabled else None
        tone=(self.gray_var.get(),self.contrast_var.get()/100,self.brightness_var.get(),
              self.illumination_var.get()/100)
        return RenderPlan(self.src_full,self._full_quad(),self._full_curves(),self._ratio(),
                          tone,glare,copy.deepcopy(self.strokes),mask,
                          retouch.METHODS[self.method_var.get()],self.radius_var.get(),
                          self.full_rect,self.full_base)

    def _prepare_zoom(self,repaired):
        if self.worker_busy:return
        plan=self._plan()
        def finish(result):
            self.full_rect=plan.rect
            self.full_base=plan.base
            if repaired:self.full_repaired=result
            self._draw_right()
        self._run('Увеличение',plan.repaired if repaired else plan.adjusted,finish)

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
        def finish(result):
            src,small,candidates=result
            self._install_source(path,src,small)
            note=self._detect_corners(candidates)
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
        self.src_full=src
        self.src_work=small
        self.source_path=str(Path(path).resolve())
        self.result_turns={}
        self.legacy_rotation=0
        self.strokes=[]
        self.undo_stack=[]
        self.scan_strokes={}
        self.project_path=self.clone_anchor=None
        self.active_corner=self.active_curve=None
        self.painting=False
        self.zoom_var.set('Вписать')
        self.zoom_center=[.5,.5]
        self.working_preview=self.corrected_preview=None
        self._invalidate_geometry()

    def _full_size(self):
        q=self._full_quad()
        h,w=self.src_full.shape[:2]
        if self.curves is None and self._ratio() is None and np.allclose(
                q,[[0,0],[w-1,0],[w-1,h-1],[0,h-1]],rtol=0,atol=.005):
            return w,h
        return output_size(q,self._ratio())

    def _ratio(self):
        mode=RATIOS[self.ratio_var.get()]
        if mode!='custom':return mode
        a=float(self.custom_w.get().replace(',','.'))
        b=float(self.custom_h.get().replace(',','.'))
        if a<=0 or b<=0:raise ValueError('Пропорции должны быть положительными.')
        return a/b

    def _full_quad(self):
        ph,pw=self.src_work.shape[:2];h,w=self.src_full.shape[:2]
        factor=np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])
        return self.quad*factor

    def _full_curves(self):
        if self.curves is None:
            return None
        ph,pw=self.src_work.shape[:2];h,w=self.src_full.shape[:2]
        return self.curves*np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])

    def _snapshot(self):
        return dict(candidates=self.border_candidates,index=self.candidate_index,cycles=self.edge_cycles.copy(),
                    scan_strokes=self.scan_strokes,quad=self.quad.tolist() if self.quad is not None else None,
                    curves=self.curves.tolist() if self.curves is not None else None,
                    strokes=copy.deepcopy(self.strokes),
                    ratio=self.ratio_var.get(),custom_w=self.custom_w.get(),custom_h=self.custom_h.get(),
                    gray=self.gray_var.get(),contrast=self.contrast_var.get(),brightness=self.brightness_var.get(),
                    illumination=self.illumination_var.get(),
                    auto=self.auto_mask_enabled,approved_auto=self.approve_auto_var.get(),
                    sensitivity=self.sensitivity_var.get(),
                    method=self.method_var.get(),radius=self.radius_var.get(),
                    turns=self.result_turns.copy(),zoom_center=self.zoom_center[:],
                    clone_anchor=self.clone_anchor,auto_mask=self.auto_mask_full,
                    glare_enabled=self.glare_enabled,glare_aligned=self.glare_aligned,
                    glare_mask=self.glare_mask,glare_second_path=self.glare_second_path)

    def _remember(self,keep_sides=False):
        if self.side_editor and not keep_sides:self.side_editor.leave()
        if self.src_full is not None:
            self.undo_stack.append(self._snapshot())
            if len(self.undo_stack)>45:self.undo_stack.pop(0)

    def undo(self):
        if self.worker_busy:return
        if self.side_editor:
            self.side_editor.cancel()
            return
        if not self.undo_stack:
            self.status_var.set('История пуста.');return
        self._restore_state()

    def _restore_state(self):
        state=self.undo_stack.pop()
        self.edge_cycles=state['cycles']
        self.scan_strokes=state['scan_strokes']
        self.border_candidates=state['candidates']
        self.candidate_index=state['index']
        self.result_turns=state['turns']
        self.zoom_center=state['zoom_center']
        self.clone_anchor=state['clone_anchor']
        self.quad=np.asarray(state['quad'],np.float32)
        self.curves=np.asarray(state['curves'],np.float32) if state.get('curves') is not None else None
        self.strokes=state['strokes']
        self.ratio_var.set(state['ratio']);self.custom_w.set(state['custom_w']);self.custom_h.set(state['custom_h'])
        self.gray_var.set(state['gray']);self.contrast_var.set(state['contrast'])
        self.brightness_var.set(state['brightness']);self.illumination_var.set(state['illumination'])
        self.sensitivity_var.set(state['sensitivity']);self.method_var.set(state['method'])
        self.radius_var.set(state['radius'])
        self._invalidate_geometry()
        self.auto_mask_full=state.get('auto_mask')
        self.auto_mask_enabled=bool(state['auto'] and self.auto_mask_full is not None)
        self.approve_auto_var.set(bool(state.get('approved_auto',False)))
        self.glare_enabled=bool(state.get('glare_enabled',False))
        self.glare_var.set(self.glare_enabled)
        self.glare_aligned=state.get('glare_aligned')
        self.glare_mask=state.get('glare_mask')
        self.glare_second_path=state.get('glare_second_path')
        self.full_base=self.full_repaired=self.preview_repaired=None
        self._recompute_preview()
        self.status_var.set('Последнее изменение отменено.')

    def _invalidate_geometry(self):
        self.glare_var.set(False)
        self.full_rect=self.full_base=self.full_repaired=self.preview_repaired=None
        self.auto_mask_full=None
        self.mask_id=None
        self.auto_mask_enabled=False
        self.approve_auto_var.set(False)
        self.glare_enabled=False;self.glare_aligned=None;self.glare_mask=None

    def _invalidate_tone(self):
        self.full_base=self.full_repaired=self.preview_repaired=None
        self.auto_mask_full=None
        self.mask_id=None
        self.auto_mask_enabled=False
        self.approve_auto_var.set(False)

    def _recompute_preview(self):
        if self.src_work is None:return
        try:
            self.corrected_preview=rectify(self.src_work,self.quad,self._ratio(),width_limit=1600,curves=self.curves)
            self.working_preview=adjust_photo(self.corrected_preview,self.gray_var.get(),
                self.contrast_var.get()/100,self.brightness_var.get(),self.illumination_var.get()/100)
            self._draw_both()
        except Exception as exc:
            self.status_var.set(f'Ошибка геометрии или пропорций: {exc}')
            self._draw_left()

    def _geometry_changed(self):
        if self.src_full is None:return
        self._remember();self._invalidate_geometry();self._recompute_preview()
        self.status_var.set('Геометрия изменена. Проверь положение ретуши.')

    def _tone_slider(self,*args):
        if self.src_full is None or self.worker_busy:return
        self._invalidate_tone()
        if self.preview_job is not None:self.root.after_cancel(self.preview_job)
        self.preview_job=self.root.after(90,self._tone_changed)

    def _tone_changed(self):
        if self.src_full is None:return
        if self.worker_busy:
            self.preview_job=self.root.after(100,self._tone_changed)
            return
        self.preview_job=None
        self._invalidate_tone();self._recompute_preview()

    def _repair_changed(self):
        self.full_repaired=self.preview_repaired=None
        if self.method_var.get()=='Бигармоника':
            if not retouch.available():
                messagebox.showinfo('Дополнительная ретушь',retouch.INSTALL_NOTE,parent=self.root)
                self.method_var.set('Telea')
            else:
                self.status_var.set('Бигармоника подходит для тонких царапин. Результат зависит от формы маски, радиус не нужен.')
        self._draw_right()

    def _detect_corners(self,candidates):
        """Find several independent candidate outlines, without altering pixels."""
        self.manual_active=False
        self.manual_points=[]
        self.scan_strokes={}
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
        small=self.src_work
        def finish(candidates):
            self._remember()
            note=self._detect_corners(candidates)
            self._invalidate_geometry()
            self._recompute_preview()
            self.status_var.set(note)
        self._run('Поиск границ',lambda report:photo_quad_candidates(small,maximum=32),finish)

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
        self._invalidate_geometry()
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
        self._remember()
        if self._is_scan():
            self.border_candidates=self._scan_frames()
            self.scan_strokes={**self.scan_strokes,self.candidate_index:self.strokes}
            self.strokes=copy.deepcopy(self.scan_strokes.get(index,[]))
            self.clone_anchor=None
            self.zoom_center=[.5,.5]
        self.candidate_index=index
        selected=self.border_candidates[self.candidate_index]
        self.quad=selected.corners.copy()
        self.curves=selected.curves.copy() if selected.curves is not None else None
        self._invalidate_geometry();self._recompute_preview()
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
        self._remember()
        h,w=self.src_work.shape[:2]
        if self._is_scan():
            self.border_candidates=[]
            self.result_turns={}
            self.strokes=[]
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
        self.result_turns[self._cycle_key()]=(self.rotate_count+k)%4
        self.zoom_center=rotate_point(self.zoom_center,k)
        self._draw_right()
        label=f'Фото №{self.candidate_index+1}' if self._is_scan() else 'Результат'
        orientation=('без поворота','90° влево','180°','90° вправо')[self.rotate_count]
        self.status_var.set(f'{label} · {orientation}. Оригинал и рамки сохранены.')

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
        h,w=self.src_full.shape[:2]
        name=Path(self.source_path).name
        if len(name)>38:name=name[:28]+'…'+name[-8:]
        self.file_var.set(f'{name}    ·    {w} × {h}    ·    {self.src_full.itemsize*8} бит')
        scan=self._is_scan()
        self.batch_button.state(['!disabled' if scan else 'disabled'])
        self.detect_button.configure(text='НАЙТИ ВСЕ' if scan else 'НАЙТИ КОНТУР')
        self.next_button.configure(text='СЛЕДУЮЩЕЕ ФОТО' if scan else 'ДРУГОЙ ВАРИАНТ')
        self.count_var.set(f'Фото {self.candidate_index+1} из {len(self.border_candidates)}' if scan else '')
        cycle=self._edge_position()
        self.edge_button.configure(text='УТОЧНИТЬ ГРАНИЦЫ'+(f'  {cycle[2]+1}/{len(cycle[0])}' if cycle else ''))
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
                    self._remember()
                    self.quad=candidate
                    self.curves=None
                    self.manual_active=False;self.manual_points=[]
                    if not self._is_scan():self.border_candidates=[]
                    self._invalidate_geometry();self._recompute_preview()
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
            self._invalidate_geometry();self._recompute_preview()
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

    def _render_right_array(self,arr):
        auto=self._auto_for_shape(arr.shape[:2]);mask,_=draw_strokes(arr.shape[:2],self.strokes,auto)
        if self.side_editor and self.side_editor.drag is not None:
            return arr
        if self.show_repair_var.get() and not self.painting and (mask.any() or any(s['kind']=='clone' for s in self.strokes)):
            method=retouch.METHODS[self.method_var.get()]
            radius=float(self.radius_var.get())
            if method=='biharmonic':
                if self.preview_repaired is not None:
                    arr=self.preview_repaired
                elif not self.worker_busy:
                    source,strokes=arr,copy.deepcopy(self.strokes)
                    def work(report):
                        return apply_repairs(source,strokes,auto,method,radius)[0]
                    def finish(image):
                        self.preview_repaired=image
                        self._draw_right()
                    self._run('Бигармоническая ретушь',work,finish)
            else:
                arr,_=apply_repairs(arr,self.strokes,auto,method,radius)
        if self.show_mask_var.get() and mask.any():
            img=display_rgb(arr).copy()
            selected=mask>0
            img[selected]=(img[selected].astype(np.float32)*.48 +
                           np.float32([255,57,74])*.52).astype(np.uint8)
            return img
        return display_rgb(arr)

    def _draw_right(self):
        c=self.right_canvas;c.delete('all')
        if self.working_preview is None:
            self.right_mapping=None
            c.create_text(c.winfo_width()/2,c.winfo_height()/2,
                          text='Здесь появится результат',fill=self.palette.muted,
                          font=('Segoe UI',-15),justify='center');return
        try:
            if self.zoom_var.get()=='Вписать':
                arr=self._render_right_array(self.working_preview)
                self._fit_canvas(c,rotate_result(arr,self.rotate_count),'right')
            else:
                # At 100%/200% paint and inspect pixels at actual export resolution.
                repaired=self.show_repair_var.get() and not self.painting
                if self.full_base is None or (repaired and self.full_repaired is None):
                    self._prepare_zoom(repaired)
                    return
                base=self.full_base
                h,w=rotate_result(base,self.rotate_count).shape[:2]
                cw,ch=c.winfo_width(),c.winfo_height()
                zoom=2 if self.zoom_var.get()=='200%' else 1
                tw=max(1,min(w,int((cw-8)/zoom)))
                th=max(1,min(h,int((ch-8)/zoom)))
                sx=int(np.clip(round(self.zoom_center[0]*w-tw/2),0,max(0,w-tw)))
                sy=int(np.clip(round(self.zoom_center[1]*h-th/2),0,max(0,h-th)))
                x,y,rw,rh=result_viewport(base.shape,(sx,sy,tw,th),self.rotate_count)
                raw=self.full_repaired if repaired else base
                crop=display_rgb(rotate_result(raw[y:y+rh,x:x+rw],self.rotate_count))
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
                dw,dh=tw*zoom,th*zoom
                out=ImageTk.PhotoImage(Image.fromarray(crop).resize((dw,dh),Image.Resampling.NEAREST),master=self.root)
                x0,y0=(cw-dw)//2,(ch-dh)//2
                c.create_image(x0,y0,anchor='nw',image=out)
                self.right_image=out
                self.right_mapping=(x0,y0,float(zoom),sx,sy,w,h)
            if self.clone_anchor is not None and self.right_mapping is not None:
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
        if self.src_full is None:return
        choices=['Вписать','100%','200%']
        at=choices.index(self.zoom_var.get())
        delta=direction if direction is not None else (1 if e.delta>0 else -1)
        self.zoom_var.set(choices[max(0,min(2,at+delta))]);self._draw_right()

    def _pan_begin(self,e):
        self.pan_start=(e.x,e.y);self.pan_center_start=tuple(self.zoom_center)

    def _pan_drag(self,e):
        if self.pan_start is None or self.zoom_var.get()=='Вписать' or self.right_mapping is None:return
        s=self.right_mapping[2];w,h=self.right_mapping[5:]
        self.zoom_center=[float(np.clip(self.pan_center_start[0]-(e.x-self.pan_start[0])/s/w,0,1)),
                          float(np.clip(self.pan_center_start[1]-(e.y-self.pan_start[1])/s/h,0,1))]
        self._draw_right()

    def _paint_start(self,e):
        if self.working_preview is None or self.right_mapping is None:return
        p=self._normalized(self.right_mapping,e.x,e.y)
        if p is None:return
        if bool(e.state&0x0001) and e.num==1:
            self.clone_anchor=p
            self.status_var.set('Источник штампа выбран. Переключись на «Штамп» и рисуй ЛКМ.')
            self._draw_right();return
        if e.num==1 and self.tool_var.get()=='Штамп':
            if self.clone_anchor is None:
                self.status_var.set('Сначала укажи источник штампа: Shift+ЛКМ на снимке.');return
            kind='clone'
        else:
            kind='paint' if e.num==1 else 'erase'
        self._remember()
        w,h=self._full_size()
        radius=self.brush_size.get()/min(w,h)
        stroke={'kind':kind,'points':[p],'radius':radius}
        if kind=='clone':stroke['source']=self.clone_anchor[:]
        self.strokes.append(stroke)
        self.painting=True;self.paint_kind=kind
        self.full_repaired=self.preview_repaired=None;self._draw_right()

    def _paint_move(self,e):
        if not self.painting or not self.strokes or self.right_mapping is None:return
        p=self._normalized(self.right_mapping,e.x,e.y)
        if p is None:return
        last=self.strokes[-1]['points'][-1]
        if np.linalg.norm(np.asarray(last)-p)<.0003:return
        self.strokes[-1]['points'].append(p)
        self.full_repaired=self.preview_repaired=None;self._draw_right()

    def _paint_finish(self,e):
        if self.painting:
            self.painting=False
            self.full_repaired=self.preview_repaired=None;self._draw_right()

    def auto_scratch(self):
        if self.src_full is None or self.worker_busy:return
        plan=self._plan()
        sensitivity=self.sensitivity_var.get()
        def work(report):
            base=plan.adjusted(report)
            report('Поиск царапин в полном разрешении…')
            mask=suggest_scratch_mask(base,sensitivity)
            return mask,int(np.count_nonzero(mask))
        def finish(result):
            self._remember()
            self.full_rect,self.full_base=plan.rect,plan.base
            self.auto_mask_full,count=result
            self.mask_id=None
            self.auto_mask_enabled=True
            self.approve_auto_var.set(False)
            self.full_repaired=self.preview_repaired=None
            self.show_mask_var.set(True)
            self.show_repair_var.set(False)
            self._draw_right()
            self.status_var.set(f'Найдено {count:,} пикселей. Проверь красную маску, ошибочные участки сотри правой кнопкой.')
        self._run('Поиск царапин',work,finish)

    def clear_auto(self):
        if not self.auto_mask_enabled:return
        self._remember();self.auto_mask_enabled=False
        self.auto_mask_full=None;self.approve_auto_var.set(False);self.full_repaired=self.preview_repaired=None
        self._draw_right()
        self.status_var.set('Автоматические предложения убраны, ручные штрихи сохранены.')

    def clear_repairs(self):
        if not self.strokes and not self.auto_mask_enabled:return
        if not messagebox.askyesno('Очистить ретушь','Удалить все штрихи и маску трещин?',parent=self.root):return
        self._remember();self.strokes=[];self.auto_mask_full=None;self.auto_mask_enabled=False
        self.approve_auto_var.set(False)
        self.full_repaired=self.preview_repaired=None;self._draw_right()

    def _toggle_glare(self):
        if self.glare_var.get() and self.glare_aligned is None:
            self.glare_var.set(False)
            self.status_var.set('Сначала добавь второй кадр той же бумажной фотографии.')
            return
        self._remember()
        self.glare_enabled=self.glare_var.get()
        self.full_base=self.full_repaired=self.preview_repaired=None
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
            self.full_base=self.full_repaired=self.preview_repaired=None
            self._draw_right()
            self.status_var.set(f'Второй кадр подключён (совмещение {quality:.2f}). '
                                'Сверь области бликов на 100%: автоматическая замена может ошибаться.')
        self._run('Второй кадр',work,finish)

    def _project_data(self,project_path,encode=True):
        if self.source_path is None:raise ValueError('Нет открытого снимка.')
        src_path=Path(self.source_path)
        try: source=os.path.relpath(src_path,Path(project_path).parent)
        except ValueError:source=str(src_path)
        h,w=self.src_work.shape[:2]
        q=self.quad.astype(np.float64);q[:,0]/=w;q[:,1]/=h
        return {
            'version':2,'source':source,'rotate':self.legacy_rotation,
            'result_turns':self.rotate_count,
            'quad_normalized':q.tolist(),'ratio':self.ratio_var.get(),
            'scan_index':self.candidate_index if self._is_scan() else 0,
            'scan_frames':[dict(quad=(item.corners/[w,h]).tolist(),turns=self.result_turns.get(i,0),
                                curves=None if item.curves is None else (item.curves/[w,h]).tolist())
                           for i,item in enumerate(self._scan_frames())],
            'curves_normalized':(self.curves.astype(np.float64)/[w,h]).tolist() if self.curves is not None else None,
            'custom_w':self.custom_w.get(),'custom_h':self.custom_h.get(),
            'gray':self.gray_var.get(),'contrast':self.contrast_var.get(),
            'brightness':self.brightness_var.get(),'illumination':self.illumination_var.get(),
            'auto':self.auto_mask_enabled,'auto_approved':self.approve_auto_var.get(),
            'sensitivity':self.sensitivity_var.get(),
            'method':self.method_var.get(),'inpaint_radius':self.radius_var.get(),
            'strokes':self.strokes,'glare_source':self.glare_second_path if self.glare_aligned is not None else None,
            'glare_enabled':self.glare_enabled,
            'auto_mask_png':(base64.b64encode(cv2.imencode('.png',self.auto_mask_full)[1]).decode('ascii')
                             if encode and self.auto_mask_enabled and self.auto_mask_full is not None else None),
            '_note':'All brush coordinates are normalized; originals are never modified.'
        }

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
        mask=self.auto_mask_full if self.auto_mask_enabled else None
        def work(report):
            if mask is not None:
                report('Сжатие маски…')
                data['auto_mask_png']=base64.b64encode(cv2.imencode('.png',mask)[1]).decode('ascii')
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
        def read(data):
            original=Path(path).parent/data['source']
            if not original.exists():
                replacement=filedialog.askopenfilename(parent=self.root,title='Укажи исходное фото для проекта')
                if not replacement:return
                original=Path(replacement)
            def work(report):
                return read_source(original,report,data)
            self._run('Открытие проекта',work,lambda result:install(data,original,result))

        def install(data,original,result):
            src,small,(q,curves,mask,frames,index)=result
            self._install_source(original,src,small)
            # v2 projects from earlier versions store frames relative to a
            # previously rotated source. New rotations affect the result only.
            self.legacy_rotation=int(data.get('rotate',0))%4
            self.result_turns={i:int(frame.get('turns',0))%4 for i,frame in enumerate(data.get('scan_frames',[]))}
            if not frames:self.result_turns[-1]=int(data.get('result_turns',0))%4
            self.quad=q;self.curves=curves
            self.border_candidates=frames;self.candidate_index=index
            self.manual_active=False;self.manual_points=[]
            self.ratio_var.set(data.get('ratio','По контуру'))
            self.custom_w.set(data.get('custom_w','10'));self.custom_h.set(data.get('custom_h','15'))
            self.gray_var.set(data.get('gray',True));self.contrast_var.set(data.get('contrast',100))
            self.brightness_var.set(data.get('brightness',0))
            self.illumination_var.set(data.get('illumination',0))
            self.sensitivity_var.set(data.get('sensitivity',50))
            method=data.get('method','Telea')
            self.method_var.set(method if method in retouch.METHODS else 'Telea')
            self.radius_var.set(data.get('inpaint_radius',2.2))
            self.strokes=data.get('strokes',[])
            self.project_path=str(path)
            self._invalidate_geometry();self._recompute_preview()
            if mask is not None and mask.shape==self._full_size()[::-1]:
                self.auto_mask_full=mask
                self.auto_mask_enabled=True
                self.approve_auto_var.set(bool(data.get('auto_approved',False)))
            self._draw_right()
            if method=='Бигармоника' and not retouch.available():
                self.status_var.set(retouch.INSTALL_NOTE)
            else:
                self.status_var.set('Проект открыт. При необходимости добавь второй кадр для бликов заново.')
        self._run('Чтение проекта',lambda report:load_project(path),read)

    def _format_hint(self,*args):
        if self.format_var.get()==FORMATS['lossless'][0]:
            self.status_var.set('JPEG SOF3 сохраняет все пиксели. Некоторые просмотрщики его не открывают.')
        elif self.format_var.get()==FORMATS['jpeg'][0]:
            self.status_var.set('Обычный JPEG с качеством 100 совместим с большинством программ. Есть потери.')
        else:
            self.status_var.set('Формат без потерь • '+self.format_var.get())

    def _format(self):
        mode=next(key for key,value in FORMATS.items() if value[0]==self.format_var.get())
        if mode in ('jpeg','webp') and self.src_full.dtype==np.uint16:
            raise ValueError('Для 16 бит выбери PNG, TIFF или JPEG без потерь.')
        return mode,FORMATS[mode][1]

    def save_image(self,archive=False):
        if self.src_full is None or self.worker_busy:return
        try:
            mode,ext=self._format()
            plan=self._plan(export=True)
            turns=self.rotate_count
            number=f'_{self.candidate_index+1:02d}' if self._is_scan() else ''
            name=Path(self.source_path).stem+number+('_архивный' if archive else '_восстановлено')
            if mode=='lossless':name+='_lossless'
            pattern={'.jpg':'*.jpg *.jpeg','.tif':'*.tif *.tiff'}.get(ext,'*'+ext)
            path=filedialog.asksaveasfilename(parent=self.root,title=FORMATS[mode][0],
                  defaultextension=ext,initialfile=name+ext,filetypes=[(FORMATS[mode][0],pattern)])
            if not path:return
            if Path(path).resolve()==Path(self.source_path).resolve():
                raise ValueError('Нельзя перезаписывать исходный файл.')
        except Exception as exc:
            messagebox.showerror('Экспорт',str(exc),parent=self.root)
            return
        def work(report):
            image=plan.geometry(report) if archive else plan.repaired(report)
            image=rotate_result(image,turns)
            report('Запись • '+FORMATS[mode][0]+'…')
            export_image(path,image,mode)
            return image.shape[:2]
        def finish(size):
            h,w=size
            self.status_var.set(f'Сохранено • {w} × {h} • {FORMATS[mode][0]} • {Path(path).name}')
        self._run('Экспорт',work,finish)

    def save_scan(self):
        if self.worker_busy or not self._is_scan():return
        try:
            mode,ext=self._format()
        except ValueError as exc:
            messagebox.showerror('Экспорт',str(exc),parent=self.root)
            return
        n=len(self.border_candidates)
        folder=filedialog.askdirectory(parent=self.root,title=f'Сохранить {n} фото без ретуши и тоновых настроек')
        if not folder:return
        src=self.src_full
        h,w=src.shape[:2]
        ph,pw=self.src_work.shape[:2]
        factor=np.float32([(w-1)/(pw-1),(h-1)/(ph-1)])
        frames=[(item.corners*factor,None if item.curves is None else item.curves*factor,self.result_turns.get(i,0))
                for i,item in enumerate(self._scan_frames())]
        stem=Path(self.source_path).stem
        def work(report):
            for i,(q,curves,turns) in enumerate(frames,1):
                report(f'Выравнивание и запись фото {i} из {n}…')
                path=Path(folder)/f'{stem}_{i:02d}{ext}'
                suffix=1
                while path.exists():
                    suffix+=1
                    path=Path(folder)/f'{stem}_{i:02d}_{suffix}{ext}'
                export_image(path,rotate_result(rectify(src,q,curves=curves),turns),mode)
        def finish(_):
            self.status_var.set(f'Сохранено {n} фото без ретуши • {folder}')
        self._run('Экспорт скана',work,finish)


def main():
    root=TkinterDnD.Tk() if TkinterDnD is not None else tk.Tk()
    PhotoRectApp(root)
    root.mainloop()


if __name__=='__main__':
    main()
