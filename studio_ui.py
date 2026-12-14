"""PhotoRect workspace, including the light and dark palettes."""
from dataclasses import dataclass
import os
from pathlib import Path
import tkinter as tk
from tkinter import ttk, font
from photo_core import FORMATS
from retouch import METHODS
from version import VERSION

# ArtCraft Launcher 0.20.9 theme colours. Hairlines are composited on the page.
@dataclass(frozen=True)
class Palette:
    bg: str
    well: str
    ink: str
    strong: str
    muted: str
    line: str
    border: str
    blue: str
    inverse: str
    on_inverse: str


LIGHT = Palette('#f2f1ee', '#e9e8e4', '#101014', '#000000', '#666664',
                '#cecdcb', '#989795', '#1659c4', '#101014', '#f2f1ee')
DARK = Palette('#121316', '#060607', '#f2f1ee', '#ffffff', '#989896',
               '#333437', '#6c6c6c', '#74aaff', '#ffffff', '#0b0b0c')
ACCENT = '#2d81ff'
RED = '#d63832'
MONO = ('Consolas', -12, 'bold')
PREFERENCE = Path(os.getenv('APPDATA') or Path.home()/'.config')/'PhotoRect'/'theme.txt'


def initial_palette():
    try:
        return DARK if PREFERENCE.read_text(encoding='utf8').strip() == 'dark' else LIGHT
    except (OSError,UnicodeError):
        return LIGHT


def _fonts(root):
    available = set(font.families(root))
    root.body = 'Inter' if 'Inter' in available else 'Segoe UI'
    root.medium = 'Inter SemiBold' if 'Inter SemiBold' in available else 'Segoe UI Semibold'
    root.display = 'Arial Black' if 'Arial Black' in available else root.medium


def _button_layout(root, theme):
    # Nine-slice images keep one-pixel outlines at any width. Use a full-size
    # fill because Tk tiles small centres one blit per tile on Windows.
    root.swatches = {}
    def swatch(name):
        root.swatches[name] = tk.PhotoImage(master=root, width=300, height=46)
        return root.swatches[name]
    regular, accent, hover, down, focus, disabled = [
        swatch(k) for k in ('regular','accent','hover','down','focus','disabled')]
    for name, normal, active in [('Flat', regular, hover), ('Solid',accent,down),
                                 ('Quiet',swatch('quiet'),hover)]:
        theme.element_create(name+'.edge','image',normal,
                             ('disabled',disabled),('pressed',down),('active',active),
                             ('focus',focus),width=1,height=1,border=1,sticky='nsew')
        theme.layout(name+'.TButton',[(name+'.edge',dict(sticky='nsew',children=[
            ('Button.padding',dict(sticky='nsew',children=[('Button.label',dict(sticky='nsew'))]))]))])
    theme.element_create('Tab.edge','image',regular,('selected',accent),
                         ('active',hover),('focus',focus),width=1,height=1,border=1,sticky='nsew')
    theme.layout('Tab.TRadiobutton',[('Tab.edge',dict(sticky='nsew',children=[
        ('Radiobutton.padding',dict(sticky='nsew',children=[
            ('Radiobutton.label',dict(sticky='nsew'))]))]))])


def style(root, p):
    root.configure(bg=p.bg)
    st = ttk.Style(root)
    if not hasattr(root,'swatches'):
        _fonts(root)
        st.theme_use('clam')
        _button_layout(root,st)
    for key, (bg,edge) in {
        'regular':(p.bg,p.border), 'accent':(p.inverse,p.inverse),
        'quiet':(p.bg,p.line), 'hover':(p.inverse,p.inverse),
        'down':(p.blue,p.blue), 'focus':(p.bg,p.blue), 'disabled':(p.bg,p.line)
    }.items():
        tile = root.swatches[key]
        tile.put(edge,to=(0,0,300,46))
        tile.put(bg,to=(1,1,299,45))
    root.option_add('*TCombobox*Listbox.background',p.bg)
    root.option_add('*TCombobox*Listbox.foreground',p.ink)
    root.option_add('*TCombobox*Listbox.selectBackground',p.inverse)
    root.option_add('*TCombobox*Listbox.selectForeground',p.on_inverse)
    root.option_add('*TCombobox*Listbox.font',(root.body,-13))
    st.configure('.',font=(root.body,-13),background=p.bg,foreground=p.ink,
                 bordercolor=p.line,darkcolor=p.line,lightcolor=p.line,focuscolor=p.blue)
    st.configure('TFrame',background=p.bg)
    st.configure('Rule.TFrame',background=p.line)
    st.configure('TLabel',background=p.bg,foreground=p.ink)
    st.configure('Muted.TLabel',foreground=p.muted,font=(root.body,-12))
    st.configure('Mono.TLabel',foreground=p.muted,font=('Consolas',-12))
    st.configure('Section.TLabel',font=MONO,foreground=p.strong)
    st.configure('Blue.TLabel',font=MONO,foreground=p.blue)
    st.configure('Brand.TLabel',font=(root.display,-19),foreground=p.strong)
    for name in ('Flat.TButton','Quiet.TButton','Solid.TButton','Tab.TRadiobutton'):
        primary = name=='Solid.TButton'
        st.configure(name,background=p.bg,foreground=p.on_inverse if primary else p.ink,
                     font=MONO,padding=(9,7),width=0,anchor='center',borderwidth=0)
        st.map(name,foreground=[('disabled',p.muted),('pressed',p.bg),('selected',p.on_inverse),
                                ('active',p.on_inverse),('focus',p.ink)])
    st.configure('Small.Quiet.TButton',padding=(6,5))
    st.configure('Small.Solid.TButton',padding=(6,5))
    st.configure('Tab.TRadiobutton',padding=(8,8))
    st.configure('Theme.Quiet.TButton',font=('Segoe UI Symbol',-18),padding=(10,2))
    st.configure('Turn.Quiet.TButton',font=('Segoe UI Symbol',-14),padding=(6,5))
    for kind in ('TEntry','TSpinbox','TCombobox'):
        st.configure(kind,background=p.bg,fieldbackground=p.bg,foreground=p.ink,
                     padding=5,bordercolor=p.line,lightcolor=p.bg,darkcolor=p.bg,
                     insertcolor=p.ink,arrowcolor=p.ink,arrowsize=12)
        st.map(kind,background=[('active',p.well),('readonly',p.bg)],
               fieldbackground=[('readonly',p.bg)],foreground=[('readonly',p.ink)],
               selectbackground=[('readonly',p.bg)],selectforeground=[('readonly',p.ink)],
               lightcolor=[('focus',p.bg)],darkcolor=[('focus',p.bg)],
               bordercolor=[('focus',p.blue),('active',p.border)])
    st.configure('TCheckbutton',background=p.bg,foreground=p.ink,indicatorbackground=p.bg,
                 indicatorforeground=p.on_inverse,indicatormargin=5,padding=(0,3))
    st.map('TCheckbutton',background=[('active',p.bg)],
           indicatorbackground=[('selected',p.inverse),('active',p.well)])
    st.configure('Horizontal.TProgressbar',background=ACCENT,troughcolor=p.well,
                 borderwidth=0,lightcolor=ACCENT,darkcolor=ACCENT)
    st.configure('Horizontal.TScale',background=p.inverse,troughcolor=p.line,
                 borderwidth=0,sliderlength=12)


def refresh_theme(app):
    p = app.palette
    if app.root.cget('background') != p.bg:
        style(app.root,p)
    app.theme_button.configure(text='☀' if p == DARK else '☾')
    app.status_label.configure(foreground=p.muted)
    app.welcome.configure(highlightbackground=p.line)
    for canvas in (app.left_canvas,app.right_canvas,app.welcome):
        canvas.configure(bg=p.well)
    for scale in app.sliders:
        scale.configure(bg=p.inverse,activebackground=p.blue,troughcolor=p.line,
                        highlightbackground=p.bg,highlightcolor=p.blue)
    for box in app.combos:
        # Recolour already-opened menus too, not just future popdowns.
        popdown = f'{box}.popdown.f.l'
        if app.root.tk.call('winfo','exists',popdown):
            app.root.tk.call(popdown,'configure','-background',p.bg,'-foreground',p.ink,
                             '-selectbackground',p.inverse,'-selectforeground',p.on_inverse)
    draw_welcome(app)


def toggle_theme(app):
    if app.worker_busy:
        return
    app.palette = LIGHT if app.palette == DARK else DARK
    refresh_theme(app)
    app._draw_both()
    try:
        PREFERENCE.parent.mkdir(parents=True,exist_ok=True)
        PREFERENCE.write_text('dark' if app.palette == DARK else 'light',encoding='utf8')
    except OSError:
        app.status_var.set('Тема изменена до закрытия программы. Не удалось сохранить выбор.')


def draw_welcome(app):
    c,p = app.welcome,app.palette
    c.delete('all')
    w,h = c.winfo_width(),c.winfo_height()
    if w<100 or h<100 or app.src_work is not None:
        return
    x,y = w//2,h//2
    # Registration corners and a pair of loose prints inside the drop target.
    for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1)):
        a,b = (21 if sx==1 else w-21),(21 if sy==1 else h-21)
        c.create_line(a+sx*18,b,a,b,a,b+sy*18,fill=p.border,width=1)
    cy = y-64
    c.create_polygon(x-48,cy-24,x+26,cy-40,x+39,cy+15,x-35,cy+31,
                     outline=p.ink,fill=p.bg,width=2)
    c.create_rectangle(x-30,cy-20,x+48,cy+38,fill=p.bg,outline=p.ink,width=2)
    c.create_polygon(x-23,cy+30,x-2,cy+3,x+13,cy+19,x+24,cy+9,x+41,cy+30,
                     fill=p.blue,outline='')
    c.create_oval(x+19,cy-11,x+31,cy+1,fill=ACCENT,outline='')
    c.create_text(x,y+15,text='Перетащите фото или скан',font=(app.root.medium,-23),fill=p.strong)
    c.create_text(x,y+47,text='или нажмите здесь, чтобы выбрать файл',
                  font=(app.root.body,-14),fill=p.muted)
    c.create_text(x,y+87,text='JPEG   PNG   TIFF   WEBP   BMP',font=MONO,fill=p.blue)


def build(app,ratios):
    root = app.root
    app.sliders,app.combos = [],[]
    def row(parent,gap=0):
        r=ttk.Frame(parent)
        r.pack(fill='x',pady=gap)
        return r

    def rule(parent,vertical=False):
        line=ttk.Frame(parent,style='Rule.TFrame',width=1,height=1)
        if vertical:
            line.pack(side='left',fill='y',padx=17)
        else:
            line.pack(fill='x')

    def label(parent,text,kind=''):
        return ttk.Label(parent,text=text,style=kind+'TLabel')

    def button(parent,text,cmd,kind='Quiet'):
        return ttk.Button(parent,text=text,command=cmd,style=kind+'.TButton')

    def combo(parent,var,values,command=None,width=12):
        box=ttk.Combobox(parent,textvariable=var,values=values,state='readonly',width=width,
                         font=(root.body,-12))
        app.combos.append(box)
        if command:box.bind('<<ComboboxSelected>>',lambda e:command())
        return box

    def check(parent,title,var,cmd=None):
        ttk.Checkbutton(parent,text=title,variable=var,command=cmd).pack(anchor='w')

    def slider(parent,title,var,lo,hi,cmd=None):
        line=row(parent,1)
        label(line,title).pack(side='left')
        ttk.Label(line,textvariable=var,width=4,anchor='e',style='Blue.TLabel').pack(side='right')
        scale=tk.Scale(line,variable=var,from_=lo,to=hi,orient='horizontal',showvalue=False,
                       length=106,width=8,sliderlength=10,sliderrelief='flat',bd=0,
                       highlightthickness=1,command=cmd)
        scale.pack(side='right',padx=(6,0),pady=7)
        app.sliders.append(scale)

    def group(parent,text):
        rule(parent)
        head=ttk.Frame(parent,padding=(13,8,13,6))
        head.pack(fill='x')
        label(head,text.upper(),'Section.').pack(side='left')
        body=ttk.Frame(parent,padding=(13,0,13,8))
        body.pack(fill='x')
        return body

    footer=ttk.Frame(root,padding=(18,8))
    footer.pack(side='bottom',fill='x')
    ttk.Frame(root,style='Rule.TFrame',height=1).pack(side='bottom',fill='x')
    app.progress=ttk.Progressbar(footer,mode='indeterminate',length=130)
    app.elapsed=ttk.Label(footer,style='Mono.TLabel')
    app.status_label=ttk.Label(footer,textvariable=app.status_var,style='Mono.TLabel',anchor='w',width=1)
    app.status_label.pack(side='left',fill='x',expand=True)
    content=app.content=ttk.Frame(root)
    content.pack(fill='both',expand=True)

    brand=row(content)
    label(brand,'PHOTORECT','Brand.').pack(side='left',padx=(18,0),pady=7)
    rule(brand,True)
    label(brand,f'V{VERSION}','Blue.').pack(side='left',padx=(0,22))
    app.theme_button=button(brand,'☾',lambda:toggle_theme(app),'Theme.Quiet')
    app.theme_button.pack(side='right',fill='y')
    root.bind('<Control-Shift-T>',lambda e:toggle_theme(app))
    app.file_var=tk.StringVar(value='ФОТОГРАФИИ И СКАНЫ')
    ttk.Label(brand,textvariable=app.file_var,style='Mono.TLabel',width=1).pack(side='left',expand=True,fill='x')
    rule(content)
    actions=ttk.Frame(content,padding=(18,13))
    actions.pack(fill='x')
    button(actions,'ОТКРЫТЬ ФОТО',app.open_dialog,'Flat').pack(side='left')
    button(actions,'ОТКРЫТЬ ПРОЕКТ',app.open_project_dialog).pack(side='left',padx=(7,0))
    button(actions,'СОХРАНИТЬ ПРОЕКТ',app.save_project_dialog).pack(side='left',padx=(7,0))
    button(actions,'ОТМЕНИТЬ  CTRL+Z',app.undo).pack(side='left',padx=(7,0))
    button(actions,'  ЭКСПОРТ  ↑  ',app.save_image,'Solid').pack(side='right',fill='y',padx=(8,0))
    app.format_var=tk.StringVar(value=FORMATS['png'][0])
    combo(actions,app.format_var,[f[0] for f in FORMATS.values()],width=26).pack(side='right',fill='y')

    work=ttk.Frame(content,padding=(18,1,18,14))
    work.pack(fill='both',expand=True)
    side=ttk.Frame(work,width=292)
    side.pack(side='right',fill='y',padx=(15,0))
    side.pack_propagate(False)
    tabs=row(side)
    tabs.columnconfigure((0,1),weight=1,uniform='tabs')
    stack=ttk.Frame(side,style='Rule.TFrame',padding=(1,0,1,1))
    stack.pack(fill='both',expand=True)
    stack.rowconfigure(0,weight=1)
    stack.columnconfigure(0,weight=1)
    app.tool_page=tk.StringVar(value='Обработка')
    edit,repair=ttk.Frame(stack),ttk.Frame(stack)
    for col,(title,page) in enumerate((('Обработка',edit),('Ретушь',repair))):
        page.grid(row=0,column=0,sticky='nsew')
        tab=ttk.Radiobutton(tabs,text=title.upper(),variable=app.tool_page,value=title,
                            style='Tab.TRadiobutton',command=page.tkraise)
        tab.grid(row=0,column=col,sticky='ew')
    edit.tkraise()

    geo=group(edit,'Геометрия')
    r=row(geo,2)
    app.detect_button=button(r,'НАЙТИ КОНТУР',app.auto_detect,'Flat')
    app.detect_button.pack(side='left',expand=True,fill='x',padx=(0,3))
    app.next_button=button(r,'ДРУГОЙ ВАРИАНТ',app.next_candidate)
    app.next_button.pack(side='left',expand=True,fill='x',padx=(3,0))
    r=row(geo,2)
    button(r,'4 УГЛА ВРУЧНУЮ',app.start_manual).pack(side='left',expand=True,fill='x')
    button(r,'↶ 90°',lambda:app.rotate(1),'Turn.Quiet').pack(side='left',padx=5)
    button(r,'↷ 90°',lambda:app.rotate(-1),'Turn.Quiet').pack(side='left')
    r=row(geo,2)
    button(r,'ВЕСЬ КАДР',app.use_full_frame,'Small.Quiet').pack(side='right')
    check(r,'Кривые края',app.curve_var,app._toggle_curves)
    r=row(geo,3)
    label(r,'Пропорции').pack(side='left',padx=(0,7))
    combo(r,app.ratio_var,list(ratios),app._geometry_changed,13).pack(fill='x',expand=True)
    custom=ttk.Frame(geo)
    label(custom,'Ширина / высота').pack(side='left')
    for var in (app.custom_h,app.custom_w):
        entry=ttk.Entry(custom,textvariable=var,width=5)
        entry.pack(side='right')
        entry.bind('<Return>',lambda e:app._geometry_changed())
        if var==app.custom_h:label(custom,'×').pack(side='right',padx=4)
    def show_custom(*_):
        if app.ratio_var.get()=='Свои пропорции':
            custom.pack(fill='x',pady=2)
        else:
            custom.pack_forget()
    app.ratio_var.trace_add('write',show_custom)

    light=group(edit,'Свет и цвет')
    slider(light,'Контраст',app.contrast_var,60,150,app._tone_slider)
    slider(light,'Яркость',app.brightness_var,-60,60,app._tone_slider)
    slider(light,'Ровный свет',app.illumination_var,0,100,app._tone_slider)
    check(light,'Чёрно-белое фото',app.gray_var,app._tone_changed)
    export=group(edit,'Экспорт без ретуши')
    button(export,'АРХИВНЫЙ ОРИГИНАЛ',lambda:app.save_image(archive=True),'Flat').pack(fill='x',pady=2)
    app.batch_button=button(export,'ВСЕ ФОТО СО СКАНА',app.save_scan,'Flat')
    app.batch_button.pack(fill='x',pady=2)
    app.batch_button.state(['disabled'])

    brush=group(repair,'Кисть и штамп')
    r=row(brush,2)
    label(r,'Инструмент').pack(side='left')
    combo(r,app.tool_var,['Трещины','Штамп']).pack(side='right')
    slider(brush,'Кисть, пикс.',app.brush_size,1,60)
    slider(brush,'Чувствит.',app.sensitivity_var,0,100)
    button(brush,'ПРЕДЛОЖИТЬ ТРЕЩИНЫ',app.auto_scratch,'Flat').pack(fill='x',pady=2)
    r=row(brush,2)
    button(r,'СНЯТЬ МАСКУ',app.clear_auto).pack(side='left',fill='x',expand=True,padx=(0,4))
    button(r,'СТЕРЕТЬ РЕТУШЬ',app.clear_repairs).pack(side='left',fill='x',expand=True)
    check(brush,'Красная маска',app.show_mask_var,app._draw_right)
    check(brush,'Показать ретушь',app.show_repair_var,app._draw_right)
    check(brush,'Автомаска при экспорте',app.approve_auto_var)
    r=row(brush,3)
    label(r,'Метод').pack(side='left')
    combo(r,app.method_var,list(METHODS),app._repair_changed,17).pack(side='right')
    r=row(brush,3)
    label(r,'Радиус').pack(side='left')
    radius=ttk.Spinbox(r,from_=1,to=10,increment=.5,textvariable=app.radius_var,width=6,
                       command=app._repair_changed)
    radius.pack(side='right')
    radius.bind('<Return>',lambda e:app._repair_changed())
    app.method_var.trace_add('write',lambda *_:radius.state(
        ['disabled' if app.method_var.get()=='Бигармоника' else '!disabled']))
    glare=group(repair,'Блики')
    button(glare,'ДОБАВИТЬ ВТОРОЙ КАДР',app.add_glare_photo,'Flat').pack(fill='x',pady=2)
    check(glare,'Применять второй кадр',app.glare_var,app._toggle_glare)
    label(glare,'ЛКМ выделяет, ПКМ стирает.\nShift + ЛКМ задаёт источник.','Muted.').pack(anchor='w',pady=3)

    area=ttk.Frame(work)
    area.pack(fill='both',expand=True)
    area.columnconfigure((0,1),weight=1,uniform='views')
    area.rowconfigure(0,weight=1)
    for col,title in enumerate(('ОРИГИНАЛ','РЕЗУЛЬТАТ')):
        pane=ttk.Frame(area,style='Rule.TFrame',padding=1)
        pane.grid(row=0,column=col,sticky='nsew',padx=(0,7) if not col else (7,0))
        head=ttk.Frame(pane,height=33)
        head.pack(fill='x')
        head.pack_propagate(False)
        label(head,title,'Section.').pack(side='left',padx=12)
        if col:
            combo(head,app.zoom_var,['Вписать','100%','200%'],app._draw_right,9).pack(side='right',padx=2)
        else:
            app.count_var=tk.StringVar()
            ttk.Label(head,textvariable=app.count_var,style='Blue.TLabel').pack(side='right',padx=12)
        rule(pane)
        canvas=tk.Canvas(pane,highlightthickness=0,width=1,height=1,cursor='crosshair')
        canvas.pack(fill='both',expand=True)
        if col:app.right_canvas=canvas
        else:app.left_canvas=canvas
        rule(pane)
        if col:
            ttk.Label(pane,text='Колесо — масштаб, СКМ — сдвиг',style='Muted.TLabel',
                      padding=(12,9)).pack(fill='x')
        else:
            actions=ttk.Frame(pane,padding=(5,4))
            actions.pack(fill='x')
            app.edge_button=button(actions,'УТОЧНИТЬ ГРАНИЦЫ',app.review_edges,'Small.Quiet')
            app.edge_button.pack(side='left',fill='x',expand=True,padx=(0,4))
            app.two_button=button(actions,'ПО ДВУМ СТОРОНАМ',app.start_sides,'Small.Quiet')
            app.two_button.pack(side='left',fill='x',expand=True)
            app.side_mode=button(actions,'ПО ТОЧКАМ',lambda:app.side_action('toggle_points'),'Small.Quiet')
            app.side_cancel=button(actions,'ОТМЕНА',lambda:app.side_action('cancel'),'Small.Quiet')
            app.side_ok=button(actions,'ВЗЯТЬ ПАРУ',lambda:app.side_action('accept'),'Small.Solid')

    # One open target covers the entire preview until a file loads successfully.
    welcome=app.welcome=tk.Canvas(area,highlightthickness=1,highlightbackground=app.palette.line,
                                  cursor='hand2',width=1,height=1)
    welcome.place(relwidth=1,relheight=1)
    welcome.bind('<Configure>',lambda event:draw_welcome(app))
    welcome.bind('<Button-1>',lambda event:app.open_dialog())
    refresh_theme(app)
