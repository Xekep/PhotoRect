"""Direct manipulation of two reference edges on the main PhotoRect canvas."""
import numpy as np

from photo_core import is_valid_quad
from studio_ui import ACCENT, MONO
from two_sides import (align_frame, corresponding_sides, fit_two_sides,
                       pair_error, resize_side, suggest_pair)

GOLD = '#ffc249'
ADJUST_NOTE = 'Жёлтые края закреплены. Тяни синие за квадраты. Ctrl — сменить пару. Enter — готово, Esc — отмена.'


def hit_side(points, pointer, radius=15):
    edges = np.roll(points,-1,axis=0)-points
    t = np.sum((pointer-points)*edges,axis=1)/np.maximum(1.,np.sum(edges**2,axis=1))
    distances = np.linalg.norm(points+edges*np.clip(t,0,1)[:,None]-pointer,axis=1)
    nearest = int(np.argmin(distances))
    return nearest if distances[nearest]<=radius else None


class SideEditor:
    def __init__(self,app):
        self.app = app
        self.factor = np.float32((np.array(app.src_full.shape[1::-1])-1)/
                                 (np.array(app.src_work.shape[1::-1])-1))
        self.shape = app.src_full.shape
        self.original = app._full_quad()
        self.points = []
        self.drag = None
        self.pending = None
        self.changed = False
        self.suggest()

    def suggest(self):
        self.mode = 'pick'
        self.pending = None
        self.points.clear()
        q = self.app._full_quad()
        self.auto = suggest_pair(q,self.shape)
        self.selected = []
        if self.auto:
            self.selected = list(self.auto)
            err = pair_error(q,*self.auto)
            kind = 'Параллельные стороны' if self.auto[1]-self.auto[0]==2 else 'Прямой угол'
            note = f'{kind}, отклонение {err:.1f}°. Тяни синие края или выбери две стороны через Ctrl.'
        else:
            note = 'Подходящей пары в пределах 3° нет. Выбери два края через Ctrl или нажми «По точкам».'
        self.app.status_var.set(note)

    def controls(self):
        app = self.app
        app.edge_button.pack_forget()
        app.two_button.pack_forget()
        for b in (app.side_mode,app.side_cancel,app.side_ok):
            b.pack(side='left',fill='x',expand=True,padx=1)
        app.side_mode.configure(text='К граням' if self.mode=='points' else 'По точкам')
        app.side_ok.configure(text='Готово' if self.mode=='adjust' else 'Взять пару')
        app.side_ok.state(['!disabled' if len(self.selected)==2 else 'disabled'])

    def leave(self):
        app = self.app
        app.side_editor = None
        if app.preview_job is not None and self.drag is not None:
            app.root.after_cancel(app.preview_job)
            app.preview_job = None
        for b in (app.side_mode,app.side_cancel,app.side_ok):
            b.pack_forget()
        app.edge_button.pack(side='left',fill='x',expand=True,padx=(0,4))
        app.two_button.pack(side='left',fill='x',expand=True)
        app.left_canvas.configure(cursor='crosshair')
        app._draw_left()

    def cancel(self):
        app = self.app
        self.leave()
        if self.changed:
            app._restore_state()
        app.status_var.set('Выбор сторон отменён.')

    def accept(self):
        if self.mode=='adjust':
            self.leave()
            self.app._draw_right()
            self.app.status_var.set('Рамка сохранена. Ctrl+Z вернёт прежние границы.')
        elif self.mode=='pick' and len(self.selected)==2:
            self.lock()

    def toggle_points(self):
        self.drag = self.pending = None
        if self.mode=='points':
            self.suggest()
        else:
            self.mode = 'points'
            self.points.clear()
            self.selected = []
            self.auto = None
            self.point_note()
        self.app._draw_left()

    def point_note(self):
        self.app.status_var.set(f'Сторона {1+len(self.points)//2} из 2. Отметь две точки вдоль края. Правая кнопка отменяет точку.')

    def back(self):
        if self.mode=='points':
            if self.points:self.points.pop()
            self.point_note()
        else:
            self.suggest()
        self.app._draw_left()

    def draw(self,points):
        self.controls()
        app = self.app
        c = app.left_canvas
        if self.mode=='points':
            c.create_polygon(*points.ravel(),outline='white',fill='',dash=(4,5))
            x0,y0,s,*_ = app.left_mapping
            for i,pt in enumerate(self.points):
                xy = pt/self.factor*s+[x0,y0]
                if i%2:
                    c.create_line(*previous,*xy,fill=GOLD,width=3)
                previous = xy
                x,y = xy
                c.create_oval(x-8,y-8,x+8,y+8,fill=GOLD,outline='black')
                c.create_text(x,y,text=str(i+1),fill='black',font=MONO)
            return
        for i,(a,b) in enumerate(zip(points,np.roll(points,-1,axis=0))):
            color = GOLD if i in self.selected else ACCENT
            c.create_line(*a,*b,fill='#151515',width=5)
            c.create_line(*a,*b,fill=color,width=3)
            x,y = (a+b)*.5
            if (self.mode=='adjust' or self.auto) and i not in self.selected:
                c.create_rectangle(x-7,y-7,x+7,y+7,fill=ACCENT,outline='white',width=2)
            else:
                c.create_oval(x-9,y-9,x+9,y+9,fill=color,outline='black')
                c.create_text(x,y,text=str(i+1),font=MONO,fill='black' if i in self.selected else 'white')
        if self.mode=='adjust':
            w,h = app._full_size()
            if app.rotate_count%2:w,h=h,w
            dx,dy = app._full_quad()[1]-app._full_quad()[0]
            angle = np.degrees(np.arctan2(dy,dx))
            note = f'{w} × {h}  ·  {angle:+.1f}°'
        else:
            note = 'Выбор сторон'
        app.count_var.set((f'№{app.candidate_index+1}  ·  ' if app._is_scan() else '')+note)

    def hit(self,e):
        x0,y0,s,*_ = self.app.left_mapping
        return hit_side(self.app.quad*s+[x0,y0],np.array([e.x,e.y]))

    def hover(self,e):
        app = self.app
        app.left_canvas.delete('loupe')
        if self.mode=='points':
            return
        edge = self.hit(e)
        cursor = 'crosshair'
        if edge is not None:
            if (self.mode=='adjust' or self.auto) and edge not in self.selected and not getattr(e,'state',0)&4:
                cursor = 'sb_v_double_arrow' if edge%2==0 else 'sb_h_double_arrow'
            else:
                cursor = 'hand2'
        app.left_canvas.configure(cursor=cursor)
        app._corner_hint(e)

    def lock(self):
        app = self.app
        try:
            if self.mode=='points':
                rect = fit_two_sides(self.points,self.shape,self.original if app._is_scan() else None)
                selected = corresponding_sides(rect,self.points)
            else:
                selected = tuple(self.selected)
                rect = align_frame(app._full_quad(),selected,self.shape)
            # Manual frames may overlap. Keep the automatic detector's
            # separation rules independent of explicit user adjustments.
            if not is_valid_quad(rect/self.factor):
                raise ValueError('Рамка слишком мала. Уточни стороны.')
        except ValueError as exc:
            if self.mode=='points':
                self.points.pop()
            else:
                self.selected = self.selected[:1]
                self.auto = None
            app.status_var.set(str(exc))
            app._draw_left()
            return False
        if not self.changed:
            app._remember(keep_sides=True)
            self.changed = True
        self.mode = 'adjust'
        self.selected = list(selected)
        self.auto = None
        app.ratio_var.set('По контуру')
        app.zoom_var.set('Вписать')
        app.zoom_center = [.5,.5]
        app.curves = None
        self.update_rect(rect)
        if self.pending is None:app._recompute_preview()
        app.status_var.set(ADJUST_NOTE)
        return True

    def update_rect(self,rect):
        app = self.app
        app.quad = rect/self.factor
        if app._is_scan():
            app.border_candidates = app._scan_frames()
        if self.drag is None:
            app._reframe()
        else:
            app._invalidate_geometry()

    def press(self,e):
        app = self.app
        if self.mode=='points':
            p = app._pixel(app.left_mapping,e.x,e.y)
            if p is None:return
            self.points.append(np.asarray(p)*self.factor)
            if len(self.points)==4:
                self.lock()
            else:
                self.point_note()
                app._draw_left()
            return
        i = self.hit(e)
        if i is None:
            app.status_var.set('Нажми на линию рамки или маркер в середине стороны.')
            return
        ctrl = bool(getattr(e,'state',0)&4)
        if (self.auto or (ctrl and self.mode=='adjust')) and i not in self.selected:
            self.pending = (i,np.array([e.x,e.y]))
            return
        if self.mode=='adjust' and not ctrl:
            if i in self.selected:
                app.status_var.set('Этот край закреплён. Чтобы выбрать другую пару, зажми Ctrl и щёлкни две стороны.')
            else:
                self.drag = (i,app._full_quad(),np.array([e.x,e.y]))
            return
        if self.auto or self.mode=='adjust':
            self.selected = []
            self.mode = 'pick'
            self.auto = None
        if i in self.selected:
            self.selected.remove(i)
        else:
            self.selected.append(i)
        if len(self.selected)==2:
            self.lock()
        else:
            app.status_var.set('Выбери ещё одну сторону.' if self.selected else 'Выбери две стороны рамки.')
            app._draw_left()

    def move(self,e):
        if self.pending is not None:
            i,start = self.pending
            if np.linalg.norm(np.array([e.x,e.y])-start)<3:return
            ready = self.mode=='adjust' or self.lock()
            self.pending = None
            if not ready:return
            self.drag = (i,self.app._full_quad(),start)
        if self.drag is None:return
        app = self.app
        i,base,start = self.drag
        delta = (np.array([e.x,e.y])-start)*self.factor/app.left_mapping[2]
        rect = resize_side(base,i,delta,self.shape,locked=self.selected,
                           min_length=max(16.,12.*self.factor.max()))
        edge = base[(i+1)%4]-base[i]
        normal = np.float64([-edge[1],edge[0]])/np.linalg.norm(edge)
        blocked = abs((rect[i]-base[i]-delta)@normal) > self.factor.max()/app.left_mapping[2]
        if not is_valid_quad(rect/self.factor):
            app.status_var.set('Достигнут минимальный размер рамки.')
            return
        if blocked:
            note = ('Достигнут минимальный размер рамки.' if delta@normal>0 else
                    'Достигнут край скана. Потяни границу внутрь рамки.')
        else:
            note = ADJUST_NOTE
        app.status_var.set(note)
        self.update_rect(rect)
        app._draw_left()
        if app.preview_job is not None:app.root.after_cancel(app.preview_job)
        app.preview_job = app.root.after(110,self.preview)

    def preview(self):
        self.app.preview_job = None
        self.app._recompute_preview()

    def release(self,e):
        if self.pending is not None:
            i,_ = self.pending
            self.pending = None
            self.auto = None
            self.mode = 'pick'
            self.selected = [i]
            self.app.status_var.set('Выбери ещё одну сторону.')
            self.app._draw_left()
            return
        if self.drag is None:return
        self.drag = None
        self.app._reframe()
        if self.app.preview_job is not None:
            self.app.root.after_cancel(self.app.preview_job)
        self.preview()
