"""The light tab's second page. Histogram, curve and colour controls share one preview."""
from copy import deepcopy
import json
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox

import numpy as np
import grading
import light_tools
import studio_ui
from monochrome import MonoSettings
from photo_core import save_project

TONE = ('gray','color_mode','bw_strength','bw_mix','contrast','brightness','illumination','fade')


def capture(app):
    data = app._edits()
    return {**{key:data[key] for key in TONE},
            'light':{k:v for k,v in data['light'].items() if k!='brush'}}


def validate_look(look):
    if not isinstance(look,dict) or set(look)!=set(TONE)|{'light'}:
        raise ValueError('Неверный набор настроек.')
    MonoSettings.from_project(look)
    light_tools.validate(look['light'])
    if 'brush' in look['light']:
        raise ValueError('Набор не должен содержать мазки.')
    for name,lo,hi in [('contrast',60,150),('brightness',-60,60),('illumination',0,100),('fade',0,100)]:
        if type(look[name]) is not int or not lo<=look[name]<=hi:
            raise ValueError('Неверные значения коррекции.')


class GradePanel:
    def __init__(self,a,parent,button,hint):
        self.app = a
        self.picker = False
        self.drag = None
        self.channel = tk.StringVar(value='RGB')
        self.clip = tk.BooleanVar(value=False)
        self.sliders = {}
        self.named = {}
        self.selector = tk.StringVar(value='Авто')
        nav = ttk.Frame(parent,padding=(6,5))
        nav.pack(fill='x')
        self.basic = ttk.Frame(parent)
        self.advanced = ttk.Frame(parent,padding=(9,0))
        from color_ui import ColorPanel
        self.color=ColorPanel(self,parent,button,hint)
        self.pages={'Авто':self.color.auto,'Свет и детали':self.basic,
                    'Кривая и цвет':self.advanced,'HSL':self.color.mixer}
        self.color.auto.pack(fill='both',expand=True)
        for key,label in zip(self.pages,('Авто','Свет','Кривая','HSL')):
            ttk.Radiobutton(nav,text=label,value=key,variable=self.selector,
                style='Page.Tab.TRadiobutton',command=self.switch).pack(side='left',expand=True,fill='x')
        def row():
            r = ttk.Frame(self.advanced)
            r.pack(fill='x',pady=2)
            return r
        channels = row()
        for key in grading.CHANNELS:
            ttk.Radiobutton(channels,text=key,value=key,variable=self.channel,
                style='Page.Tab.TRadiobutton',command=self.draw).pack(side='left',expand=True,fill='x')
        ttk.Checkbutton(channels,text='Потери',variable=self.clip,command=a._draw_right).pack(side='right',padx=3)
        self.graph = tk.Canvas(self.advanced,height=129,width=100,highlightthickness=0,cursor='crosshair')
        self.graph.pack(fill='x',pady=2)
        self.graph.bind('<Map>',lambda _:self.draw())
        self.graph.bind('<Configure>',lambda _:self.draw())
        self.graph.bind('<Button-1>',self.press)
        self.graph.bind('<B1-Motion>',self.motion)
        self.graph.bind('<ButtonRelease-1>',self.release)
        self.graph.bind('<Button-3>',self.remove)
        self.graph.bind('<Button-2>',self.remove)
        self.graph.bind('<Motion>',self.hover)
        self.graph.bind('<Leave>',lambda _:self.graph.delete('hover'))
        self.stats=ttk.Label(self.advanced,style='Mono.TLabel')
        self.stats.pack(anchor='w')
        for key,label in zip(grading.RANGES,('Экспозиция EV','Чёрная точка','Белая точка','Теплее','Оттенок')):
            lo,hi,default = grading.RANGES[key]
            r = row()
            ttk.Label(r,text=label).pack(side='left')
            readout=ttk.Label(r,width=5,anchor='e',style='Blue.TLabel')
            readout.pack(side='right')
            var=tk.IntVar(value=default)
            scale=tk.Scale(r,variable=var,from_=lo,to=hi,length=130,orient='horizontal',
                           showvalue=False,width=8,sliderlength=10,sliderrelief='flat',bd=0,
                           highlightthickness=1,command=lambda value,k=key:self.slide(k))
            scale.pack(side='right')
            scale.bind('<Button-1>',lambda _:self.checkpoint())
            scale.bind('<KeyPress>',lambda _:self.checkpoint())
            a.sliders.append(scale)
            self.sliders[key]=(var,readout)
        r=row()
        self.pick=button(r,'Пипетка',self.arm,'Small.Quiet','Щёлкни серую область на результате',photo=True)
        self.pick.pack(side='left',fill='x',expand=True)
        button(r,'Сброс кривой',lambda:self.reset(True),'Small.Quiet',photo=True).pack(side='left',padx=3)
        button(r,'Сброс панели',lambda:self.reset(False),'Small.Quiet',photo=True).pack(side='left')
        r=row()
        ttk.Label(r,text='Вариант').pack(side='left',padx=(0,6))
        self.slots={}
        for name in 'ABC':
            b=button(r,name,lambda n=name:self.slot(n),'Small.Quiet',
                     'Первый выбор создаёт копию текущего цвета. Выбранный вариант идёт в экспорт.',photo=True)
            b.pack(side='left',expand=True,fill='x')
            self.slots[name]=b
        r=row()
        self.presets=ttk.Combobox(r,width=10,state='readonly',font=(a.root.body,-12))
        self.presets.pack(side='left',fill='both',expand=True)
        a.combos.append(self.presets)
        self.presets.bind('<<ComboboxSelected>>',lambda _:self.load())
        button(r,'Сохранить',self.store,'Small.Quiet','Запомнить свет, цвет и ЧБ как пресет',photo=True).pack(side='left',padx=3)
        button(r,'Удалить',self.delete,'Small.Quiet','Удалить выбранный пресет').pack(side='left')
        ttk.Label(self.advanced,text='Щелчок добавляет точку, ПКМ удаляет.',style='Muted.TLabel').pack(anchor='w',pady=3)
        self.sync()

    def switch(self):
        advanced = self.selector.get()=='Кривая и цвет'
        for page in self.pages.values():page.pack_forget()
        self.pages[self.selector.get()].pack(fill='both',expand=True)
        self.sync()
        self.cancel()
        if advanced:
            self.read_presets()
            self.draw()
        self.app._draw_right()

    def enabled(self):
        return self.app.tool_page.get()=='Свет' and self.selector.get()=='Кривая и цвет'

    def ready(self):
        a=self.app
        return a.src_full is not None and not a.worker_busy and not a.side_editor

    def sync(self):
        self.color.sync()
        a=self.app
        for k,(var,label) in self.sliders.items():
            v=a.grade.get(k,grading.RANGES[k][2])
            var.set(v)
            label.configure(text=f'{v/10:+.1f}' if k=='ev' else str(v))
        for name,b in self.slots.items():
            b.configure(style='Small.Solid.TButton' if name==a.variant else 'Small.Quiet.TButton')

    def checkpoint(self):
        if self.ready():
            self.app._remember()

    def slide(self,key):
        a=self.app
        v=self.sliders[key][0].get()
        if not self.ready() or v==a.grade.get(key,grading.RANGES[key][2]):
            return
        if v==grading.RANGES[key][2]:
            a.grade.pop(key,None)
        else:
            a.grade[key]=v
        self.sync()
        a._tone_slider()

    def reset(self,curve):
        if not self.ready():return
        self.checkpoint()
        if curve:self.app.grade.pop(self.channel.get(),None)
        else:
            for key in (*grading.CHANNELS,*grading.RANGES):
                self.app.grade.pop(key,None)
        self.sync()
        self.app._tone_changed()

    def arm(self):
        if self.picker:
            self.cancel()
            return
        self.picker=True
        self.pick.configure(style='Small.Solid.TButton')
        self.app.status_var.set('Щёлкни нейтральный серый участок справа. Esc отменяет выбор.')

    def cancel(self):
        self.picker=False
        self.pick.configure(style='Small.Quiet.TButton')

    def sample(self,point):
        a=self.app
        img=a.corrected_preview
        h,w=img.shape[:2]
        x,y=round(point[0]*(w-1)),round(point[1]*(h-1))
        try:
            balance=grading.neutral(img[max(0,y-3):y+4,max(0,x-3):x+4])
        except ValueError as exc:
            a.status_var.set(str(exc))
            return
        self.checkpoint()
        a.grade.update(balance)
        self.cancel()
        self.sync()
        a._tone_changed()
        a.status_var.set('Баланс белого установлен по выбранной области.')

    def points(self):
        return self.app.grade.get(self.channel.get(),grading.IDENTITY)

    def xy(self,event):
        return (max(0,min(255,round(event.x*255/max(1,self.graph.winfo_width()-1)))),
                max(0,min(255,255-round(event.y*255/max(1,self.graph.winfo_height()-1)))))

    def nearest(self,event):
        x,y=self.xy(event)
        return next((i for i,(px,py) in enumerate(self.points()) if abs(x-px)<=7 and abs(y-py)<=14),None)

    def press(self,event):
        if not self.ready():return
        i=self.nearest(event)
        pts=deepcopy(self.points())
        x,y=self.xy(event)
        if i is None:
            if len(pts)>=32:return
            x=min(254,max(1,x))
            i=next(j for j,p in enumerate(pts) if p[0]>=x)
            if pts[i][0]!=x:pts.insert(i,[x,y])
        self.checkpoint()
        self.app.grade[self.channel.get()]=pts
        self.drag=i
        self.motion(event)

    def motion(self,event):
        if self.drag is None:return
        pts=self.points()
        i=self.drag
        x,y=self.xy(event)
        x=pts[i][0] if i in (0,len(pts)-1) else min(pts[i+1][0]-1,max(x,pts[i-1][0]+1))
        pts[i]=[x,y]
        self.draw()
        self.hover(event)
        self.app._tone_slider()

    def release(self,event):
        if self.drag is not None:
            self.drag=None
            self.app._tone_changed()

    def remove(self,event):
        i=self.nearest(event)
        if not self.ready() or i in (None,0,len(self.points())-1):return
        self.checkpoint()
        self.points().pop(i)
        self.app._tone_changed()

    def hover(self,event):
        x,y=self.xy(event)
        c=self.graph
        c.delete('hover')
        c.create_text(10,8,text=f'{x} → {y}',anchor='nw',fill=self.app.palette.ink,
                      font=studio_ui.MONO,tags='hover')

    def draw(self):
        c,a=self.graph,self.app
        if not c.winfo_ismapped():return
        c.delete('all')
        p=a.palette
        c.configure(bg=p.well)
        w,h=c.winfo_width()-1,c.winfo_height()-1
        for n in range(1,4):
            c.create_line(0,h*n/4,w,h*n/4,fill=p.line)
            c.create_line(w*n/4,0,w*n/4,h,fill=p.line)
        channel=self.channel.get()
        if a.working_preview is not None:
            arr=a.corrected_preview if a._is_before() else a.working_preview
            if a.show_repair_var.get() and not a.painting:
                if a.full_repaired is not None:
                    arr=a.full_repaired
                elif a.preview_repaired is not None:
                    arr=a.preview_repaired
            step=max(1,max(arr.shape)//500)
            sample=arr[::step,::step]
            vals=sample if sample.ndim==2 else (sample.mean(axis=2) if channel=='RGB' else sample[:,:, 'RGB'.index(channel)])
            maxval=np.iinfo(arr.dtype).max
            hist=np.bincount(np.rint(vals.astype(float)*255/maxval).astype(int).ravel(),minlength=256)
            hist=np.sqrt(hist)
            coords=[v for i,f in enumerate(hist) for v in (i*w/255,h-h*.85*f/hist.max())]
            c.create_polygon(0,h,*coords,w,h,fill=p.border)
            self.stats.configure(text=f'Тени {np.mean(vals==0):.1%}    Света {np.mean(vals==maxval):.1%}')
        color={'RGB':p.blue,'R':'#ee5555','G':'#389d6c','B':'#4387ee'}[channel]
        pts=[(x*w/255,h-y*h/255) for x,y in self.points()]
        c.create_line(*pts,fill=color,width=2)
        for x,y in pts:
            c.create_oval(x-4,y-4,x+4,y+4,fill=p.bg,outline=color,width=2)

    def apply(self,look):
        a=self.app
        data=a._edits()
        data.update(deepcopy(look))
        if a.light_strokes:data['light']['brush']=a.light_strokes
        a.apply_look(data)

    def slot(self,name):
        a=self.app
        if not self.ready() or a.variant==name:return
        self.checkpoint()
        current=capture(a)
        a.variants[a.variant]=current
        a.variant=name
        self.apply(a.variants.pop(name,current))
        a.status_var.set(f'Вариант {name} выбран для экспорта. Рамка и ретушь общие.')

    @property
    def path(self):
        return studio_ui.PREFERENCE.parent/'colour-presets.json'

    def read_presets(self):
        try:
            looks=json.loads(self.path.read_text(encoding='utf8')) if self.path.exists() else {}
            for look in looks.values():validate_look(look)
            self.named=looks
        except (ValueError,AttributeError,TypeError,OSError) as exc:
            self.app.status_var.set(f'Ошибка чтения пресетов • {exc}')
            return False
        self.presets.configure(values=sorted(self.named))
        if not self.named:self.presets.set('Мои пресеты')
        return True

    def write(self,name):
        try:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            save_project(self.path,self.named)
            self.read_presets()
            self.presets.set(name or 'Мои пресеты')
        except OSError as exc:
            messagebox.showerror('Пресеты',str(exc),parent=self.app.root)

    def store(self):
        if not self.ready() or not self.read_presets():return
        name=simpledialog.askstring('Сохранить пресет','Название набора света, цвета и ЧБ',parent=self.app.root)
        name=(name or '').strip()
        if not name:return
        if name in self.named and not messagebox.askyesno('Пресеты','Заменить пресет?',parent=self.app.root):return
        self.named[name]=capture(self.app)
        self.write(name)

    def load(self):
        if self.ready() and self.presets.get() in self.named:
            self.checkpoint()
            self.apply(self.named[self.presets.get()])

    def delete(self):
        name=self.presets.get()
        if self.read_presets() and name in self.named and messagebox.askyesno(
                'Пресеты',f'Удалить «{name}»?',parent=self.app.root):
            del self.named[name]
            self.write('')
