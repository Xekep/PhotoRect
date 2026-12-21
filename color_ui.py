"""Editable automatic adjustments and the HSL page in the Light inspector."""
import tkinter as tk
from tkinter import ttk

import color_tools as ct
from monochrome import BANDS


class ColorPanel:
    def __init__(self, panel, parent, button, hint):
        self.panel=panel
        a=self.app=panel.app
        self.auto=ttk.Frame(parent,padding=(12,4))
        self.mixer=ttk.Frame(parent,padding=(12,5))
        self.band=0
        self.values={}
        self.scales={}
        self.readouts={}

        def row(parent):
            r=ttk.Frame(parent)
            r.pack(fill='x',pady=2)
            return r

        def slider(parent,key,label,lo,hi):
            r=row(parent)
            var=self.values[key]=tk.IntVar()
            ttk.Label(r,text=label).pack(side='left')
            number=self.readouts[key]=ttk.Label(r,style='Blue.TLabel',width=5,anchor='e')
            number.pack(side='right')
            scale=self.scales[key]=tk.Scale(r,variable=var,from_=lo,to=hi,orient='horizontal',
                showvalue=False,width=8,sliderlength=11,sliderrelief='flat',bd=0,
                highlightthickness=1,length=132,command=lambda _:self.slide(key))
            scale.pack(side='right',pady=3)
            scale.bind('<Button-1>',lambda _:panel.checkpoint())
            scale.bind('<KeyPress>',lambda _:panel.checkpoint())
            a.sliders.append(scale)

        r=row(self.auto)
        self.modes=ttk.Combobox(r,state='readonly',values=list(ct.MODES.values()),
                                width=18,font=(a.root.body,-12))
        a.combos.append(self.modes)
        self.modes.current(0)
        self.modes.pack(side='left',fill='x',expand=True,padx=(0,6))
        self.apply_button=button(r,'Авто',self.apply,'Panel.Solid',
            'Подобрать значения по текущему кадру. Ctrl+Z отменяет коррекцию.',photo=True)
        self.apply_button.pack(side='right')
        self.modes.bind('<<ComboboxSelected>>',lambda _:self.apply())
        slider(self.auto,'strength','Сила, %',0,100)
        for i,(k,label) in enumerate(zip(ct.RANGES,('Экспозиция EV','Контраст','Тени','Света',
                'Чёрная точка','Белая точка','Теплее','Оттенок','Насыщенность','Красочность','Подавить рябь'))):
            if i in (0,6):
                ttk.Frame(self.auto,style='Rule.TFrame',height=1).pack(fill='x',pady=5)
            slider(self.auto,k,label,*ct.RANGES[k][:2])
        hint(self.scales['ripple'],'Сглаживает зерно и цветную рябь перед осветлением. Проверяй мелкие детали при 100%.')
        hint(self.scales['vibrance'],'Усиливает прежде всего приглушённые цвета.')
        r=row(self.auto)
        button(r,'Сравнить',lambda:a.view_repair('compare' if not a.compare else 'after'),
               'Small.Quiet',photo=True).pack(side='left',expand=True,fill='x')
        button(r,'Сброс тона',self.reset,'Small.Quiet','Сбросить параметры этой страницы',
               photo=True).pack(side='left',expand=True,fill='x',padx=(6,0))

        ttk.Label(self.mixer,text='Цветовой диапазон',style='Panel.TLabel').pack(anchor='w',pady=6)
        r=row(self.mixer)
        self.chips=[]
        for i,(title,_,color) in enumerate(BANDS):
            chip=tk.Canvas(r,width=28,height=32,highlightthickness=0,takefocus=True,cursor='hand2')
            chip.pack(side='left',expand=True,fill='x')
            for key in ('<Button-1>','<space>','<Return>'):
                chip.bind(key,lambda e,n=i:self.select(n))
            chip.bind('<Left>',lambda e:self.select((self.band-1)%8))
            chip.bind('<Right>',lambda e:self.select((self.band+1)%8))
            chip.bind('<Configure>',lambda e:self.draw())
            chip.bind('<FocusIn>',lambda e:self.draw())
            chip.bind('<FocusOut>',lambda e:self.draw())
            hint(chip,title)
            self.chips.append(chip)
        self.label=ttk.Label(self.mixer,style='Status.TLabel')
        self.label.pack(anchor='w',pady=(6,10))
        for i,label in enumerate(('Оттенок','Насыщенность','Светлота')):
            slider(self.mixer,i,label,-100,100)
        r=row(self.mixer)
        button(r,'Сброс цвета',lambda:self.clear(False),'Small.Quiet',photo=True).pack(
            side='left',fill='x',expand=True)
        button(r,'Сброс HSL',lambda:self.clear(True),'Small.Quiet',photo=True).pack(
            side='left',fill='x',expand=True,padx=(5,0))
        self.note=ttk.Label(self.mixer,style='Muted.TLabel',wraplength=260)
        self.note.pack(anchor='w',pady=10)

    def draw(self):
        p=self.app.palette
        for i,c in enumerate(self.chips):
            c.configure(bg=p.bg)
            c.delete('all')
            x=c.winfo_width()//2
            if i==self.band or c.focus_get() is c:
                c.create_oval(x-13,3,x+13,29,outline=p.ink if i==self.band else p.blue,width=2)
            c.create_oval(x-9,7,x+9,25,outline='',fill=BANDS[i][2])
            if any(self.rows()[i]):c.create_oval(x-2,14,x+2,18,fill='white',outline='black')

    def select(self,i):
        self.band=i
        self.chips[i].focus_set()
        self.sync()

    def rows(self):
        return self.app.grade.get('hsl',[[0,0,0] for _ in BANDS])

    def current(self):
        a=self.app
        return dict({k:a.grade.get(k,d) for k,d in ct.DEFAULT.items()},
                    contrast=a.contrast_var.get(),shadows=a.light_vars['shadows'].get(),
                    highlights=a.light_vars['highlights'].get())

    def set_values(self,values):
        a=self.app
        for k,v in values.items():
            if k=='contrast':a.contrast_var.set(v)
            elif k in a.light_vars:a.light_vars[k].set(v)
            elif v==ct.DEFAULT[k]:a.grade.pop(k,None)
            else:a.grade[k]=v

    def sync(self):
        a=self.app
        data=a.grade.get('auto',{})
        values=self.current()
        values.update(enumerate(self.rows()[self.band]))
        values['strength']=data.get('strength',100)
        self.modes.set(ct.MODES[data.get('mode','natural')])
        rgb=a.src_full is not None and a.src_full.ndim==3
        for k,v in values.items():
            self.values[k].set(v)
            self.readouts[k].configure(text=f'{v/10:+.1f}' if k=='ev' else str(v))
            enabled=a.src_full is not None and (rgb or k not in (0,1,2,'warmth','tint','saturation','vibrance'))
            self.scales[k].configure(state='normal' if enabled and (k!='strength' or data) else 'disabled')
        self.label.configure(text=BANDS[self.band][0])
        self.note.configure(text='Выбери цвет и настрой его отдельно. Точка отмечает изменённый диапазон.'
                            if rgb else 'Микшер доступен для цветного исходника.')
        self.draw()

    def apply(self):
        if not self.panel.ready():return
        a=self.app
        mode=list(ct.MODES)[self.modes.current()]
        goal=ct.suggest(a.corrected_preview,mode)
        self.panel.checkpoint()
        old=a.grade.get('auto',{})
        original=old.get('original',a.color_mode) if old.get('mode')=='archive' else a.color_mode
        a.grade['auto']=dict(mode=mode,strength=100,base=old.get('base',self.current()),
                             goal=goal,original=original)
        if mode=='archive':a._set_color_mode('scan')
        elif old.get('mode')=='archive' and a.color_mode=='scan':a._set_color_mode(original)
        self.set_values(goal)
        self.panel.sync()
        a._tone_changed()
        if mode=='rescue':
            a.status_var.set('Тёмный скан • настрой силу осветления и подавление ряби. Проверь детали при 100%.')
            return
        a.status_var.set(ct.MODES[mode]+' • Скорректируй ползунки или сравни результат.')

    def slide(self,key):
        if not self.panel.ready():return
        a=self.app
        v=self.values[key].get()
        if key=='strength':
            auto=a.grade.get('auto')
            if not auto or v==auto['strength']:return
            self.set_values(ct.blend(auto,v,self.current()))
            auto['strength']=v
            if auto['mode']=='archive':
                a._set_color_mode('scan' if v else auto['original'])
        elif isinstance(key,int):
            rows=self.rows()
            if rows[self.band][key]==v:return
            rows[self.band][key]=v
            if any(map(any,rows)):a.grade['hsl']=rows
            else:a.grade.pop('hsl',None)
        else:
            if v==self.current()[key]:return
            self.set_values({key:v})
        self.panel.sync()
        a._tone_slider()

    def reset(self):
        if not self.panel.ready():return
        self.panel.checkpoint()
        old=self.app.grade.pop('auto',{})
        if old.get('mode')=='archive' and self.app.color_mode=='scan':
            self.app._set_color_mode(old['original'])
        self.set_values(ct.DEFAULT)
        self.panel.sync()
        self.app._tone_changed()

    def clear(self,all_bands):
        if not self.panel.ready():return
        rows=self.rows()
        self.panel.checkpoint()
        rows[self.band]=[0,0,0]
        if all_bands or not any(map(any,rows)):self.app.grade.pop('hsl',None)
        else:self.app.grade['hsl']=rows
        self.sync()
        self.app._tone_changed()
