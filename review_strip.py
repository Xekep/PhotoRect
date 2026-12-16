"""A compact filmstrip below the two canvases, only visible for folder sessions."""
import tkinter as tk
from tkinter import ttk

from PIL import Image, ImageTk

from folder_review import STATES
from photo_core import display_rgb, rectify, rotate_result
from studio_ui import DARK


class ReviewStrip:
    def __init__(self, app, review):
        self.app = app
        self.review = review
        self.tiles = {}
        self.base = ttk.Frame(app.view_area, padding=(0, 8, 0, 0))
        bar = ttk.Frame(self.base)
        bar.pack(fill='x', pady=(0, 6))
        self.source = ttk.Combobox(bar, width=6, state='readonly', font=(app.root.body,-12))
        app.combos.append(self.source)
        self.source.pack(side='left', fill='x', expand=True)
        self.source.bind('<<ComboboxSelected>>', lambda _: review.go(self.source.current()))
        self.counts = ttk.Label(bar, style='Mono.TLabel')
        self.counts.pack(side='left', padx=8)
        self.saved = ttk.Label(bar, style='Muted.TLabel')
        self.saved.pack(side='left', padx=(0, 6))
        self.more = ttk.Button(bar, text='Правки ▾', style='Small.Quiet.TButton', command=self.popup)
        self.more.pack(side='left')
        self.menu = tk.Menu(self.more, tearoff=False)
        self.menu.add_command(label='Скопировать свет и цвет', command=review.copy_tone)
        self.menu.add_command(label='Вставить свет и цвет', command=review.paste_tone)
        self.menu.add_separator()
        self.menu.add_command(label='Вернуть в работу', command=lambda: review.mark('work'))
        self.menu.add_command(label='Завершить работу с папкой', command=self.leave)
        self.skip = ttk.Button(bar, text='Пропустить', style='Small.Quiet.TButton',
                               command=lambda: review.mark('skip'))
        self.skip.pack(side='left', padx=5)
        self.done = ttk.Button(bar, text='Готово и далее', style='Small.Solid.TButton',
                               command=lambda: review.mark('ready'))
        self.done.pack(side='left')
        row = ttk.Frame(self.base)
        row.pack(fill='x')
        self.left = ttk.Button(row, text='‹', width=2, style='Small.Quiet.TButton',
                               command=lambda: review.move(-1))
        self.left.pack(side='left', fill='y')
        self.right = ttk.Button(row, text='›', width=2, style='Small.Quiet.TButton',
                                command=lambda: review.move(1))
        self.right.pack(side='right', fill='y')
        self.canvas = tk.Canvas(row, highlightthickness=0, width=1, height=82, cursor='hand2')
        self.canvas.pack(side='left', padx=5, fill='x', expand=True)
        self.canvas.bind('<Configure>', lambda _: self.draw())
        self.canvas.bind('<Button-1>', self.click)
        self.canvas.bind('<MouseWheel>', lambda e: self.scroll(-1 if e.delta > 0 else 1))
        self.canvas.bind('<Button-4>', lambda _: self.scroll(-1))
        self.canvas.bind('<Button-5>', lambda _: self.scroll(1))
        self.export = ttk.Button(app.file_label.master, text='Экспорт готовых',
                                 style='Small.Solid.TButton', command=review.export)

    def show(self):
        self.base.grid(row=1, column=0, columnspan=2, sticky='ew')
        self.export.pack(side='right', padx=(5,0), before=self.app.file_label)
        self.saved.configure(text='Сохранение…')
        self.app.batch_button.pack_forget()

    def hide(self):
        self.base.grid_remove()
        self.export.pack_forget()
        self.tiles.clear()
        self.app.root.focus_set()
        self.canvas.delete('all')
        self.source.configure(values=())
        self.source.set('')
        self.app.detect_button.state(['!disabled'])
        self.app.full_frame_button.state(['!disabled'])

    def leave(self):
        def finish():
            self.review.detach()
            self.app.undo_stack=[]
            self.app.redo_stack=[]
            self.app.recovery.reset()
            self.app._draw_both()
            self.app.status_var.set('Очередь сохранена. Открыт один скан.')
        self.review.flush_then(finish)

    def popup(self):
        self.update_menu()
        self.menu.tk_popup(self.more.winfo_rootx(), self.more.winfo_rooty()+self.more.winfo_height())

    def update_menu(self):
        self.menu.entryconfigure(1, state='normal' if self.review.clipboard else 'disabled')

    def protect_actions(self):
        checked = any(s in ('ready','skip','work') for s in self.review.scan.states)
        self.app.detect_button.state(['disabled' if checked else '!disabled'])
        self.app.full_frame_button.state(['disabled' if self.app._is_scan() else '!disabled'])

    def refresh(self):
        r = self.review
        a = self.app
        p = a.palette
        self.canvas.configure(bg=p.well)
        self.menu.configure(bg=p.bg, fg=p.ink, activebackground=p.blue, activeforeground=p.bg)
        self.protect_actions()
        values = []
        for i, scan in enumerate(r.scans):
            state = f'{scan.states.count("ready")}/{len(scan.states)}' if scan.states else '…'
            if scan.error:
                state = 'Ошибка'
            values.append(f'{i+1}/{len(r.scans)}   {scan.path.name}   ·   {state}')
        self.source.configure(values=values)
        self.source.current(r.index)
        self.saved.configure(text='Ошибка записи' if r.save_error else
                             ('Сохранение…' if r.dirty or r.pending else 'Сохранено'))
        total = sum(len(s.states) for s in r.scans)
        ready = sum(s.states.count('ready') for s in r.scans)
        suffix = '+' if any(not s.states and not s.error for s in r.scans) else ''
        errors = sum(bool(s.error) for s in r.scans)
        self.counts.configure(text=f'Готово {ready}/{total}{suffix}' + (f'  ! {errors}' if errors else ''))
        self.export.configure(text=f'Экспорт готовых  ·  {ready}')
        self.export.state(['!disabled' if ready else 'disabled'])
        self.left.state(['!disabled' if r.index or r.frame else 'disabled'])
        last = r.index == len(r.scans)-1 and r.frame == len(r.scan.states)-1
        self.right.state(['disabled' if last else '!disabled'])
        self.update_menu()
        self.draw()

    def click(self, event):
        index = int(self.canvas.canvasx(event.x) // 123)
        if 0 <= index < len(self.review.scan.states):
            self.review.select(index)

    def scroll(self, direction):
        self.canvas.xview_scroll(direction*123, 'units')

    def draw(self):
        a, r, c = self.app, self.review, self.canvas
        if not r.active or not r.scan.states:
            return
        p = a.palette
        dark = p == DARK
        colours = {'new':p.muted, 'work':p.blue, 'ready':'#63cd99' if dark else '#12623a',
                   'skip':p.muted, 'check':'#edba67' if dark else '#8d4a00'}
        c.delete('all')
        frames = a._scan_frames()
        thumbs = {}
        for i, state in enumerate(r.scan.states):
            x = 123*i
            selected = i == r.frame
            q = frames[i].corners if frames else a.quad
            curves = frames[i].curves if frames else a.curves
            turn = a.result_turns.get(i if frames else -1, 0)
            key = (r.scan.path, q.tobytes(), None if curves is None else curves.tobytes(), turn)
            photo = self.tiles.get(key)
            if photo is None:
                try:
                    crop = rectify(a.src_work, q, width_limit=114, curves=curves)
                    img = Image.fromarray(display_rgb(rotate_result(crop, turn)))
                    img.thumbnail((114, 52), Image.Resampling.LANCZOS)
                    photo = ImageTk.PhotoImage(img, master=a.root)
                except (ValueError, ArithmeticError):
                    photo = None
            thumbs[key] = photo
            c.create_rectangle(x+1,1,x+119,80, fill=p.bg if selected else p.well,
                               outline=p.blue if selected else p.line, width=2 if selected else 1)
            if photo:
                c.create_image(x+60,30,image=photo)
            c.create_text(x+8,68,text=f'{i+1:02d}',anchor='w',fill=p.ink,font=('Consolas',-12,'bold'))
            c.create_text(x+113,68,text=STATES[state],anchor='e',fill=colours[state],
                          font=(a.root.medium,-11))
        self.tiles = thumbs
        length = 123*len(r.scan.states)
        c.configure(scrollregion=(0,0,length,82), xscrollincrement=1)
        start, width = c.canvasx(0), c.winfo_width()
        x = 123*r.frame
        if x < start or x+122 > start+width:
            c.xview_moveto(max(0, x-(width-122)/2)/length)
