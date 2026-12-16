"""Single-scan drafts. One atomic restore point per original, separate from folder approvals."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox
from zipfile import ZipFile,BadZipFile

import app_paths
import folder_review as review
from photo_jobs import read_source


def drafts():
    return app_paths.data_dir()/'Recovery'


def list_drafts():
    for target in sorted(drafts().glob('*.zip'),key=lambda f:f.stat().st_mtime_ns,reverse=True):
        try:
            with ZipFile(target) as archive:
                info=json.loads(archive.read('review.json'))
            yield Path(info['original']),target
        except (KeyError,OSError,ValueError,BadZipFile):
            continue


class Recovery:
    def __init__(self,app):
        self.app=app
        self.writer=ThreadPoolExecutor(1,thread_name_prefix='Draft')
        self.pending=None
        self.path=None
        self.failed=False
        self.timer=app.root.after(1300,self.tick)

    def reset(self):
        a=self.app
        self.path=Path(a.source_path)
        self.stamp=review.signature(self.path)
        self.target=drafts()/review.cache_file(self.path).name
        self.last=self.snapshot()[1]
        self.pending=None
        self.failed=False

    def snapshot(self):
        data=self.app._project_data(self.target,encode=False,review=True)
        # Masks and aligned glare pixels are immutable once installed.
        key=json.dumps(data,default=id,sort_keys=True)
        return data,key

    def save(self):
        a=self.app
        if self.path is None or str(self.path)!=a.source_path or a.folder.active:return
        data,key=self.snapshot()
        if key==self.last:return
        data['review_candidate']=a.candidate_index
        data['review_candidates']=review.pack_candidates(a.border_candidates)
        count=max(1,len(data['scan_frames']))
        self.pending=self.writer.submit(review.save_review,self.path,self.stamp,
                 ['work']*count,[['Вписать',[.5,.5]]]*count,data,target=self.target)
        self.last=key
        self.failed=False

    def finish(self):
        future,self.pending=self.pending,None
        try:
            future.result()
        except Exception:
            self.failed=True
            self.last=None
            raise

    def tick(self):
        a=self.app
        try:
            if not a.folder.active and not a.worker_busy:
                if self.pending and self.pending.done():self.finish()
                if not (self.pending or self.failed or a.painting or a.manual_active or a.side_editor
                        or a.preview_job or a.active_corner is not None or a.active_curve is not None):
                    self.save()
        except Exception as exc:
            self.failed=True
            a.status_var.set(f'Ошибка автосохранения • {exc}')
        finally:
            self.timer=a.root.after(1300,self.tick)

    def flush(self,follow):
        a=self.app
        if a.side_editor or a.manual_active or a.painting:
            a.status_var.set('Заверши разметку или нажми Esc перед выходом.')
            return
        self.save()
        if not self.pending:
            follow()
            return
        future=self.pending
        def finish(_):
            try:
                self.finish()
            except Exception as exc:
                if not messagebox.askyesno('Автосохранение',
                    f'Не удалось записать черновик. {exc}\nПродолжить без сохранения?',parent=a.root):
                    return
            follow()
        a._run('Запись черновика',lambda report:future.exception(),finish)

    def menu(self):
        a=self.app
        if a.worker_busy:return
        vertex=a.drafts_button
        menu=tk.Menu(vertex,tearoff=False,bg=a.palette.bg,fg=a.palette.ink,
                     activebackground=a.palette.blue,activeforeground=a.palette.bg)
        for path,target in list_drafts():
            when=datetime.fromtimestamp(target.stat().st_mtime).strftime('%d.%m.%y  %H:%M')
            menu.add_command(label=f'{when}    {path.parent.name} / {path.name}',
                             command=lambda p=path,t=target:self.restore(p,t))
        if menu.index('end') is None:
            menu.add_command(label='Пока нет автосохранений',state='disabled')
        if hasattr(self,'popup'):self.popup.destroy()
        self.popup=menu
        menu.tk_popup(vertex.winfo_rootx(),vertex.winfo_rooty()+vertex.winfo_height())

    def restore(self,path,target):
        a=self.app
        def work(report):
            stamp=review.signature(path)
            saved=review.load_review(path,stamp,target=target)
            if not saved:
                raise ValueError('Оригинал изменился. Проверь имя и дату файла.')
            data=saved[1]
            return data,read_source(path,report,data)
        def install(result):
            data,source=result
            a.folder.detach()
            a._install_project(target,data,path,source)
            a.project_path=None
            a.restore_proposals(data)
            a._recompute_preview()
            self.reset()
            a.status_var.set('Черновик восстановлен. Сохрани проект для отдельной копии.')
        a.folder.flush_then(lambda:a._run('Восстановление черновика',work,install))

    def shutdown(self):
        self.app.root.after_cancel(self.timer)
        self.writer.shutdown(wait=False)
