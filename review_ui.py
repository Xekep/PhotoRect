"""Controller for optional, manually approved folder review."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox

import ai_pack

import folder_review as review
from review_strip import ReviewStrip


class FolderController:
    def __init__(self, app):
        self.app = app
        self.scans = []
        self.strip = ReviewStrip(app, self)
        self.timer = self.pending = self.analysis = None
        self.writer = self.reader = None
        self.clipboard = None
        app.root.bind('<Control-Shift-O>', lambda _: self.choose())
        for key, step in [('Left', -1), ('Right', 1)]:
            app.root.bind(f'<{key}>', lambda e, d=step: self.arrow(e, d))
        app.root.bind('<KP_Enter>', self.enter)

    @property
    def active(self):
        return bool(self.scans)

    @property
    def scan(self):
        return self.scans[self.index]

    @property
    def frame(self):
        return self.app.candidate_index if self.app._is_scan() else 0

    def allowed(self):
        a = self.app
        if a.worker_busy:
            return False
        if (a.manual_active or a.side_editor or a.painting or a.sliding or
                a.active_corner is not None or a.active_curve is not None):
            a.status_var.set('Сначала заверши разметку или правку снимка.')
            return False
        return True

    def enter(self, event):
        a = self.app
        if a.side_editor:
            return a.side_action('accept')
        if self.active and event.widget.winfo_class() in ('Tk','Canvas','TFrame','Scale','TCheckbutton'):
            self.mark('ready')
            return 'break'

    def arrow(self, event, step):
        if self.active and event.widget.winfo_class() in ('Tk','Canvas','TFrame'):
            self.move(step)
            return 'break'

    def choose(self):
        if self.app.worker_busy:
            return
        path = filedialog.askdirectory(parent=self.app.root, title='Выбери папку сканов для проверки')
        if path:
            self.open(path)

    def open(self, folder):
        folder = Path(folder).resolve()

        def work(report):
            scans, last = review.open_scans(folder)
            for i in [last] + [i for i in range(len(scans)) if i != last]:
                try:
                    return scans, i, scans[i].read(report)
                except Exception as exc:
                    scans[i].error = str(exc)
            raise ValueError(f'Не удалось открыть сканы. {scans[last].path.name} • {scans[last].error}')

        def install(result):
            self.detach()
            self.scans, i, loaded = result
            self.writer = ThreadPoolExecutor(1, thread_name_prefix='PhotoRectSave')
            self.reader = ThreadPoolExecutor(1, thread_name_prefix='PhotoRectScan')
            self.strip.show()
            self.install(i, loaded)
            self.timer = self.app.root.after(300, self.tick)

        self.flush_then(lambda: self.app._run('Открытие папки', work, install))

    def detach(self):
        if not self.active:
            return
        if self.timer:
            self.app.root.after_cancel(self.timer)
        self.writer.shutdown(wait=False, cancel_futures=True)
        self.reader.shutdown(wait=False, cancel_futures=True)
        self.analysis = self.pending = self.timer = None
        self.scans = []
        self.clipboard = None
        self.stacks = {}
        self.redos = {}
        self.strip.hide()

    def install(self, i, loaded, frame=None):
        a = self.app
        self.index = i
        self.stamp, saved, result = loaded
        scan = self.scan
        scan.prepared = None
        scan.error = ''
        self.stacks = {}
        self.redos = {}
        self.save_error = ''
        if saved:
            info, data = saved
            a._install_project(review.cache_file(scan.path), data, scan.path, result)
            a.project_path = None
            a.restore_proposals(data)
            scan.states = info['states']
            self.views = info['views']
        else:
            src, small, (frames, turns) = result
            a._install_source(scan.path, src, small)
            a._detect_corners(frames)
            a.result_turns = turns
            scan.states = review.initial_states(frames)
            self.views = [['Вписать', [.5, .5]] for _ in scan.states]
        if frame is not None and a._is_scan():
            self.switch_frame(min(frame, len(scan.states)-1))
        self.activate()
        a.status_var.set('Проверь фотографию. Enter подтверждает её и открывает следующую.')

    def switch_frame(self, index):
        a = self.app
        if index == self.frame:
            return
        a.border_candidates = a._scan_frames()
        a.scan_edits = {**a.scan_edits, self.frame: a._edits()}
        a.candidate_index = index
        frame = a.border_candidates[index]
        a.quad = frame.corners.copy()
        a.curves = None if frame.curves is None else frame.curves.copy()
        a._apply_edits(a.scan_edits.get(index, {}))

    def activate(self):
        a = self.app
        a.undo_stack = self.stacks.setdefault(self.frame, [])
        a.redo_stack = self.redos.setdefault(self.frame, [])
        a.clone_anchor = None
        zoom, center = self.views[self.frame]
        a.zoom_var.set(zoom)
        a.zoom_center = list(center)
        self.previous = self.fingerprint()
        self.dirty = True
        a.root.focus_set()
        a._recompute_preview()
        self.refresh()

    def fingerprint(self):
        a = self.app
        edits = a._edits()
        # View toggles must never revoke approval. Masks are copy-on-write.
        for name in ('show_mask','show_repair'):
            edits.pop(name)
        edits['_mask'] = id(edits['_mask'])
        edits['_glare'] = tuple(map(id, edits['_glare'] or ()))
        return (a.quad.tobytes(), None if a.curves is None else a.curves.tobytes(),
                a.rotate_count, edits)

    def observe(self):
        state = self.fingerprint()
        if state != self.previous:
            # A structural checkpoint refers to the whole sheet. Never allow
            # restoring it to discard subsequent work on another print.
            for history in (self.stacks,self.redos):
                for idx,steps in history.items():
                    if idx != self.frame:
                        steps[:] = [s for s in steps if not s.get('layout')]
            self.scan.states[self.frame] = 'work'
            self.previous = state
            self.dirty = True
            self.refresh()
        view = [self.app.zoom_var.get(), list(self.app.zoom_center)]
        if view != self.views[self.frame]:
            self.views[self.frame] = view
            self.dirty = True

    def save(self):
        data = self.app._project_data(review.cache_file(self.scan.path), encode=False, review=True)
        data['review_depth'] = self.app.src_full.itemsize * 8
        data['review_candidates'] = review.pack_candidates(self.app.border_candidates)
        data['review_candidate'] = self.app.candidate_index
        self.pending = self.writer.submit(review.save_review, self.scan.path, self.stamp,
                                          self.scan.states.copy(), self.views.copy(), data)
        self.dirty = False
        self.save_error = ''
        self.strip.saved.configure(text='Сохранение…')

    def saved(self):
        future, self.pending = self.pending, None
        try:
            future.result()
        except Exception as exc:
            self.dirty = True
            self.save_error = str(exc)
            self.strip.saved.configure(text='Ошибка записи')
            raise
        self.strip.saved.configure(text='Сохранено')

    def flush_then(self, follow):
        """Do not replace the current scan until the last snapshot is durable."""
        a = self.app
        if a.worker_busy:
            return
        if not self.active:
            a.recovery.flush(follow)
            return
        if not self.allowed():
            return
        self.observe()
        if self.dirty:
            self.save()
        if self.pending is None:
            follow()
            return
        pending = self.pending

        def wait(report):
            return pending.exception()

        def finish(_):
            self.saved()
            follow()

        a._run('Сохранение очереди', wait, finish)

    def tick(self):
        a = self.app
        try:
            if not a.worker_busy:
                if self.pending and self.pending.done():
                    self.saved()
                if not (a.side_editor or a.manual_active or a.painting or a.active_corner is not None
                        or a.active_curve is not None or a.preview_job is not None):
                    self.observe()
                    if self.dirty and not self.pending and not self.save_error:
                        self.save()
                self.analyze_next()
        except Exception as exc:
            self.save_error = str(exc)
            self.strip.saved.configure(text='Ошибка записи')
            a.status_var.set(f'Не удалось сохранить очередь • {exc}')
        finally:
            if self.active:
                self.timer = a.root.after(550, self.tick)

    def analyze_next(self):
        if self.analysis:
            scan, future = self.analysis
            if not future.done():
                return
            self.analysis = None
            if scan is not self.scan and not scan.states:
                try:
                    scan.prepared = future.result()
                    scan.states = review.initial_states(scan.prepared[1][0])
                except Exception as exc:
                    scan.error = str(exc)
                self.refresh()
        for scan in self.scans[self.index+1:] + self.scans[:self.index]:
            if not scan.states and not scan.error:
                self.analysis = scan, self.reader.submit(review.prepare, scan)
                break

    def refresh(self):
        if self.active:
            self.strip.refresh()

    def select(self, index):
        if not self.allowed() or index == self.frame:
            return
        self.observe()
        self.switch_frame(index)
        self.activate()
        self.app.status_var.set(f'Фото {index+1} из {len(self.scan.states)} • {self.scan.path.name}')

    def go(self, index, frame=None):
        a = self.app
        self.strip.source.current(self.index)
        if not self.allowed():
            return
        if index == self.index:
            if frame is not None:
                self.select(frame)
            return
        scan = self.scans[index]

        def work(report):
            try:
                if self.analysis and self.analysis[0] is scan:
                    report('Подготовка скана…')
                    scan.prepared = self.analysis[1].result()
                return scan.read(report), ''
            except Exception as exc:
                return None, str(exc)

        def finish(result):
            data, error = result
            if error:
                scan.error = error
                self.refresh()
                raise ValueError(f'{scan.path.name} • {error}')
            self.install(index, data, frame)

        self.flush_then(lambda: a._run('Открытие скана', work, finish))

    def move(self, step):
        if not self.allowed():
            return
        j = self.frame + step
        if 0 <= j < len(self.scan.states):
            self.select(j)
        elif 0 <= self.index + step < len(self.scans):
            self.go(self.index + step, 0 if step > 0 else 31)

    def mark(self, state):
        if not self.allowed():
            return
        a = self.app
        self.observe()
        if state == 'ready':
            try:
                a._ratio()
                if a.working_preview is None:
                    raise ValueError('Сначала проверь рамку фотографии.')
            except ValueError as exc:
                a.status_var.set(str(exc))
                return
            if a.auto_mask_enabled and not a.approve_auto_var.get():
                if not messagebox.askyesno('Проверка очистки',
                        'Очистка осталась в предпросмотре. Подтвердить фото без неё?', parent=a.root):
                    return
        self.scan.states[self.frame] = state
        self.dirty = True
        self.refresh()
        self.app.root.focus_set()
        if state == 'work':
            return
        target = review.next_pending(self.scans, self.index, self.frame)
        if target:
            self.go(*target)
        else:
            self.flush_then(self.completed)

    def completed(self):
        failures = sum(bool(s.error) for s in self.scans)
        text = 'Проверка завершена. Можно экспортировать готовые фотографии.'
        if failures:
            text += f' Не удалось открыть сканов • {failures}.'
        self.app.status_var.set(text)

    def redetect(self):
        # Never lose a manually adjusted frame or move an approval to a new outline.
        a = self.app
        if not self.allowed():
            return
        self.observe()
        if any(s in ('ready', 'work', 'skip') for s in self.scan.states):
            a.status_var.set('Разметка защищена. Для выбранного фото нажми «Уточнить границы».')
            return
        from scan_auto import initial_frames, initial_turns
        from photo_core import photo_quad_candidates
        src, small = a.src_full, a.src_work
        def work(report):
            frames = initial_frames(small, photo_quad_candidates(small, maximum=32), src.shape)
            return self.stamp, None, (src, small, (frames, initial_turns(small, frames, report)))
        a._run('Поиск границ', work, lambda data: self.install(self.index, data))

    def copy_tone(self):
        if self.allowed():
            data = self.app._edits()
            keys = ('gray','color_mode','bw_strength','bw_mix','contrast','brightness','illumination','fade')
            self.clipboard = {k:data[k] for k in keys}
            self.clipboard['light'] = {k:v for k,v in data['light'].items() if k != 'brush'}
            self.app.status_var.set('Скопированы свет, тон, ЧБ и выцветание.')
            self.strip.update_menu()

    def paste_tone(self):
        if not self.allowed() or not self.clipboard:
            return
        a = self.app
        a._remember()
        data = a._edits()
        data.update(self.clipboard)
        if a.light_strokes:
            data['light'] = dict(data['light'], brush=a.light_strokes)
        a.apply_look(data)
        self.observe()
        a.status_var.set('Свет и цвет перенесены. Проверь результат.')

    def export(self):
        if not self.allowed():
            return
        self.observe()
        selected = [(s.path, s.states.copy()) for s in self.scans if 'ready' in s.states]
        if not selected:
            self.app.status_var.set('Сначала подтверди хотя бы одно фото.')
            return
        a = self.app
        try:
            mode, _ = a._format()
        except ValueError as exc:
            messagebox.showerror('Экспорт', str(exc), parent=a.root)
            return
        quality = a.quality_var.get()
        dest = filedialog.askdirectory(parent=a.root, title='Папка для готовых фотографий')
        if not dest:
            return
        folder = Path(dest).resolve()
        if folder == self.scan.path.parent:
            messagebox.showinfo('Экспорт', 'Выбери отдельную папку, чтобы копии не попали в очередь.', parent=a.root)
            return
        cached = None
        if self.scan.states[self.frame] == 'ready':
            cached = review.ActiveFrame(self.scan.path, self.stamp, self.frame, a._plan(export=True))
        def work(report):
            return review.export_ready(selected, folder, mode, quality, report, cached=cached)
        def finish(count):
            a.status_var.set(f'Сохранено готовых фото • {count} • {folder}')
        def confirm(extras):
            if extras and not ai_pack.ready():
                messagebox.showinfo('Финиш',ai_pack.INSTALL_NOTE,parent=a.root)
                return
            missing = sorted(key for key in extras if not ai_pack.extra_ready(key))
            if missing and not messagebox.askokcancel('Дополнительные модели',
                    'Загрузить модели '+', '.join(missing)+' для готовых фото? До 1,5 ГБ.', parent=a.root):
                return
            a._run('Экспорт готовых', work, finish, True)
        self.flush_then(lambda: a._run('Проверка очереди',
                        lambda report: review.check_export(selected,mode), confirm))
