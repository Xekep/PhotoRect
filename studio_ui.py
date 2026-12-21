"""PhotoRect workspace, including the light and dark palettes."""
from dataclasses import dataclass
import json
from app_paths import config_dir
import tkinter as tk
from tkinter import ttk, font
from photo_core import FORMATS, display_rgb, rotate_result
from monochrome import COLOR_MODES, BANDS, convert_color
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
PREFERENCE = config_dir()/'theme.txt'


JPEG_PRESETS=(92,95,98,100)


def export_preferences():
    try:
        data=json.loads(PREFERENCE.with_name('export.json').read_text(encoding='utf8'))
        mode,quality=data['mode'],data['quality']
        if mode in FORMATS and type(quality) is int and 1<=quality<=100:
            return mode,quality
    except (OSError,ValueError,TypeError,KeyError):
        pass
    return 'jpeg',95


def remember_export(mode,quality):
    path=PREFERENCE.with_name('export.json')
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(dict(mode=mode,quality=quality)),encoding='utf8')


def format_title(mode,quality):
    return f'JPEG {quality}' if mode=='jpeg' else FORMATS[mode][0]


def size_text(size):
    if size<1000:return f'{size} Б'
    if size<1_000_000:return f'{size/1000:.1f} КБ'.replace('.',',')
    return f'{size/1_000_000:.2f} МБ'.replace('.',',')


def initial_palette():
    try:
        return DARK if PREFERENCE.read_text(encoding='utf8').strip() == 'dark' else LIGHT
    except (OSError,UnicodeError):
        return LIGHT


def _fonts(root):
    available = set(font.families(root))
    root.body = next((name for name in ('Inter','Segoe UI','Helvetica Neue','DejaVu Sans')
                      if name in available),font.nametofont('TkDefaultFont').actual('family'))
    root.medium = next((name for name in ('Inter SemiBold','Segoe UI Semibold') if name in available),root.body)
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
                             ('focus',down if name=='Solid' else focus),width=1,height=1,border=1,sticky='nsew')
        theme.layout(name+'.TButton',[(name+'.edge',dict(sticky='nsew',children=[
            ('Button.padding',dict(sticky='nsew',children=[('Button.label',dict(sticky='nsew'))]))]))])
    root.checks={name:tk.PhotoImage(master=root,width=22,height=16)
                 for name in ('off','on','active','disabled')}
    theme.element_create('Panel.indicator','image',root.checks['off'],
                         ('disabled',root.checks['disabled']),('selected',root.checks['on']),
                         ('active',root.checks['active']))
    layout=theme.layout('TCheckbutton')
    children=layout[0][1]['children']
    children[0]=('Panel.indicator',dict(side='left',sticky=''))
    theme.layout('TCheckbutton',layout)
    theme.element_create('Tab.edge','image',swatch('quietTab'),('disabled',disabled),
                         ('selected','focus',swatch('tabFocus')),('selected',swatch('selected')),
                         ('pressed',down),('active',hover),('focus',focus),
                         width=1,height=1,border=1,sticky='nsew')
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
        'quietTab':(p.bg,p.line), 'selected':('#192b45' if p==DARK else '#e1ebfb',p.blue),
        'tabFocus':('#203b61' if p==DARK else '#cbdfff',p.blue),
        'quiet':(p.bg,p.line), 'hover':(p.well,p.blue),
        'down':(p.blue,p.blue), 'focus':(p.bg,p.blue), 'disabled':(p.bg,p.line)
    }.items():
        tile = root.swatches[key]
        tile.put(edge,to=(0,0,300,46))
        tile.put(bg,to=(1,1,299,45))
    for name,tile in root.checks.items():
        edge={'on':p.blue,'active':p.blue,'off':p.border,'disabled':p.line}[name]
        tile.put(edge,to=(0,0,16,16))
        if name=='on':
            for x,y in enumerate((7,8,9,10,9,8,7,6,5,4),3):
                tile.put(p.bg,to=(x,y-1,x+1,y+2))
        else:
            tile.put(p.bg,to=(1,1,15,15))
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
    st.configure('Status.TLabel',foreground=p.blue,font=(root.medium,-12))
    st.configure('Mono.TLabel',foreground=p.muted,font=('Consolas',-12))
    st.configure('Section.TLabel',font=MONO,foreground=p.strong)
    st.configure('Panel.TLabel',font=(root.medium,-14),foreground=p.strong)
    st.configure('Blue.TLabel',font=MONO,foreground=p.blue)
    st.configure('Brand.TLabel',font=(root.display,-19),foreground=p.strong)
    for name in ('Flat.TButton','Quiet.TButton','Solid.TButton','Tab.TRadiobutton'):
        primary = name=='Solid.TButton'
        st.configure(name,background=p.bg,foreground=p.on_inverse if primary else p.ink,
                     font=(root.medium,-13),padding=(10,6),width=0,anchor='center',borderwidth=0)
        st.map(name,foreground=[('disabled',p.muted),('selected',p.on_inverse),('pressed',p.bg),
                                ('active',p.bg if primary else p.blue),('focus',p.bg if primary else p.ink)])
    st.configure('Small.Quiet.TButton',padding=(5,4))
    st.configure('Small.Solid.TButton',padding=(6,4))
    st.map('Tab.TRadiobutton',foreground=[('disabled',p.muted),('selected',p.blue),
                                           ('pressed',p.bg),('active',p.blue)])
    st.configure('Tab.TRadiobutton',padding=(3,8),font=(root.medium,-12))
    st.configure('Reset.Quiet.TButton',padding=(5,6),width=7,font=(root.body,-12))
    st.configure('Panel.Flat.TButton',padding=(6,6))
    st.configure('Panel.Solid.TButton',padding=(6,6))
    st.configure('Tool.Tab.TRadiobutton',padding=(4,5))
    st.configure('Look.Tab.TRadiobutton',padding=(2,3),font=(root.medium,-12))
    st.configure('Page.Tab.TRadiobutton',padding=(2,6),font=(root.medium,-12))
    st.configure('Tip.TLabel',padding=(9,6),background=p.inverse,foreground=p.on_inverse,
                 font=(root.body,-12),wraplength=300)
    st.configure('Theme.Quiet.TButton',font=('Segoe UI Symbol',-18),padding=(10,2))
    st.configure('Turn.Quiet.TButton',font=('Segoe UI Symbol',-14),padding=(6,4))
    for kind in ('TEntry','TSpinbox','TCombobox'):
        st.configure(kind,background=p.bg,fieldbackground=p.bg,foreground=p.ink,
                     padding=5,bordercolor=p.line,lightcolor=p.bg,darkcolor=p.bg,
                     insertcolor=p.ink,arrowcolor=p.ink,arrowsize=12)
        st.map(kind,background=[('active',p.well),('readonly',p.bg)],
               fieldbackground=[('readonly',p.bg)],foreground=[('readonly',p.ink)],
               selectbackground=[('readonly',p.bg)],selectforeground=[('readonly',p.ink)],
               lightcolor=[('focus',p.bg)],darkcolor=[('focus',p.bg)],
               bordercolor=[('focus',p.blue),('active',p.border)])
    st.configure('TCheckbutton',background=p.bg,foreground=p.ink,padding=(0,3))
    st.map('TCheckbutton',background=[('active',p.bg)],
           foreground=[('disabled',p.muted),('active',p.blue)])
    st.configure('Horizontal.TProgressbar',background=ACCENT,troughcolor=p.well,
                 borderwidth=0,lightcolor=ACCENT,darkcolor=ACCENT)
    st.configure('Horizontal.TScale',background=p.inverse,troughcolor=p.line,
                 borderwidth=0,sliderlength=12)


def _page_icons(app):
    """Small line icons for the six tool pages, independent of installed symbol fonts."""
    from PIL import Image, ImageDraw, ImageTk

    def draw(index, color):
        image = Image.new('RGBA',(80,80))
        pen = ImageDraw.Draw(image)
        def line(*xy):
            pen.line([round(v*4) for v in xy], fill=color, width=6, joint='curve')
        if index == 0:  # crop
            line(5,1,5,15,19,15)
            line(1,5,15,5,15,19)
        elif index == 1:  # exposure
            pen.ellipse((23,23,57,57),outline=color,width=6)
            for x,y in [(0,9),(9,0),(6.5,6.5),(6.5,-6.5)]:
                for sign in (-1,1):
                    line(10+x*sign,10+y*sign,10+x*sign*.73,10+y*sign*.73)
        elif index == 2:
            pen.pieslice((8,8,72,72),90,270,fill=color)
            pen.ellipse((8,8,72,72),outline=color,width=6)
        elif index == 3:  # brush
            line(6,11,15,2,18,5,9,14,6,11)
            pen.polygon([(24,44),(36,56),(30,68),(4,72),(12,63),(14,52)],fill=color)
        elif index == 4:
            line(8,3,10,9,16,11,10,13,8,19,6,13,1,11,6,9,8,3)
            line(16,1,16,7)
            line(13,4,19,4)
        else:  # final print
            pen.rounded_rectangle((7,12,73,68),radius=6,outline=color,width=6)
            line(5.5,10,8.5,13,14.5,7)
        return ImageTk.PhotoImage(image.resize((16,16), Image.Resampling.LANCZOS),master=app.root)

    for i,tab in enumerate(app.tabs.values()):
        off,on=draw(i,app.palette.ink),draw(i,app.palette.blue)
        tab.icons=(off,on)
        tab.configure(image=(off,'selected',on,'active',on),compound='left')


def refresh_theme(app):
    p = app.palette
    if app.root.cget('background') != p.bg:
        style(app.root,p)
    app.theme_button.configure(text='☀' if p == DARK else '☾')
    _page_icons(app)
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
    if getattr(app,'folder',None):app.folder.refresh()
    if hasattr(app,'grading'):
        app.grading.draw()
        app.grading.color.draw()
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


def face_dialog(app, items):
    '''Edit thumbnail strengths without running a generative model on every face.'''
    from PIL import Image, ImageTk
    dialog=tk.Toplevel(app.root)
    dialog.title('Восстановление лиц')
    dialog.configure(bg=app.palette.bg)
    dialog.resizable(False,False)
    dialog.transient(app.root)
    dialog.grab_set()
    dialog.bind('<Escape>',lambda e:dialog.destroy())
    body=ttk.Frame(dialog,padding=16)
    body.pack()
    ttk.Label(body,text='Сила восстановления, %',style='Section.TLabel').pack(anchor='w')
    ttk.Label(body,text='При 0% лицо останется без обработки. Настройки действуют на ИИ-копию.',
              style='Muted.TLabel').pack(anchor='w',pady=(3,10))
    rows=ttk.Frame(body)
    rows.pack(fill='x')
    levels=[tk.IntVar(master=dialog,value=item[3]) for item in items]
    def show(start):
        for widget in rows.winfo_children():widget.destroy()
        for i in range(start,min(start+4,len(items))):
            line=ttk.Frame(rows,padding=(0,4))
            line.pack(fill='x')
            thumb=ImageTk.PhotoImage(Image.fromarray(items[i][2]),master=dialog)
            label=ttk.Label(line,image=thumb)
            label.image=thumb
            label.pack(side='left')
            ttk.Label(line,text=f'№ {i+1}').pack(side='left',padx=12)
            p=app.palette
            scale=tk.Scale(line,from_=0,to=100,variable=levels[i],orient='horizontal',
                           showvalue=False,width=10,sliderlength=14,bd=0,highlightthickness=1,
                           bg=p.inverse,activebackground=p.blue,troughcolor=p.line,
                           highlightbackground=p.bg,highlightcolor=p.blue)
            scale.pack(side='left',expand=True,fill='x')
            ttk.Label(line,textvariable=levels[i],style='Blue.TLabel',width=4,anchor='e').pack(side='right')
        back.configure(command=lambda:show(start-4))
        forward.configure(command=lambda:show(start+4))
        back.state(['disabled' if start==0 else '!disabled'])
        forward.state(['disabled' if start+4>=len(items) else '!disabled'])
        page.configure(text=f'{start//4+1} / {(len(items)+3)//4}')
    def save(same=False):
        app._remember()
        app._set_face_levels([] if same else [[x,y,value.get()] for (x,y,_,_),value in zip(items,levels)])
        app.status_var.set('Настройки лиц сохранены. Для ИИ-копии нажми «Просмотр и сохранение».')
        dialog.destroy()
    nav=ttk.Frame(body)
    if len(items)>4:nav.pack(fill='x',pady=4)
    back=ttk.Button(nav,text='Назад',style='Small.Quiet.TButton')
    back.pack(side='left')
    forward=ttk.Button(nav,text='Далее',style='Small.Quiet.TButton')
    forward.pack(side='right')
    page=ttk.Label(nav,style='Mono.TLabel',anchor='center')
    page.pack(fill='x',expand=True)
    show(0)
    buttons=ttk.Frame(body,padding=(0,12,0,0))
    buttons.pack(fill='x')
    ttk.Button(buttons,text='Общий ползунок',command=lambda:save(True),
               style='Quiet.TButton').pack(side='left')
    ttk.Button(buttons,text='Применить',command=save,style='Solid.TButton').pack(side='right')
    ttk.Button(buttons,text='Отмена',command=dialog.destroy,style='Quiet.TButton').pack(side='right',padx=6)


def refresh_looks(app):
    """Show the available profiles at full strength on the selected print."""
    if app.tool_page.get()!='ЧБ' or app.corrected_preview is None:return
    from PIL import Image, ImageTk, ImageOps
    import numpy as np
    frame=rotate_result(app.corrected_preview,app.rotate_count)
    # Use a common centre crop so portrait and landscape samples are never stretched.
    sample=ImageOps.fit(Image.fromarray(display_rgb(frame)),(82,43),method=Image.Resampling.LANCZOS)
    for mode,control in app.look_buttons.items():
        thumbnail=Image.fromarray(convert_color(np.asarray(sample),mode))
        control.image=ImageTk.PhotoImage(thumbnail,master=app.root)
        control.configure(image=control.image)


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

    app.photo_buttons=[]
    def button(parent,text,cmd,kind='Quiet',tip=None,photo=False):
        control=ttk.Button(parent,text=text,command=cmd,style=kind+'.TButton')
        if tip:hint(control,tip)
        if photo:app.photo_buttons.append(control)
        return control

    def combo(parent,var,values,command=None,width=12):
        box=ttk.Combobox(parent,textvariable=var,values=values,state='readonly',width=width,
                         font=(root.body,-12))
        app.combos.append(box)
        if command:box.bind('<<ComboboxSelected>>',lambda e:command())
        return box

    def check(parent,title,var,cmd=None):
        control=ttk.Checkbutton(parent,text=title,variable=var,command=cmd)
        control.pack(anchor='w')
        return control

    def slider(parent,title,var,lo,hi,cmd=None,chip=None):
        line=row(parent,1)
        if chip:
            ttk.Label(line,text='●',foreground=chip,font=(root.body,-14)).pack(side='left',padx=(0,4))
        label(line,title).pack(side='left')
        ttk.Label(line,textvariable=var,width=4,anchor='e',style='Blue.TLabel').pack(side='right')
        scale=tk.Scale(line,variable=var,from_=lo,to=hi,orient='horizontal',showvalue=False,
                       length=122 if chip else 106,width=8,sliderlength=10,sliderrelief='flat',bd=0,
                       highlightthickness=1,command=cmd)
        scale.pack(side='right',padx=(5,0),pady=5 if chip else 7)
        app.sliders.append(scale)
        if cmd==app._tone_slider or var is app.face_strength or var is app.scan_strength:
            # Keep one undo step for a complete drag, including the original mask.
            saved=None
            def begin(event):
                nonlocal saved
                if app.src_full is not None and not app.worker_busy:
                    saved=(var.get(),app._snapshot())
            def finish(event):
                nonlocal saved
                if saved is not None and saved[0]!=var.get() and not app.worker_busy:
                    app._remember(snapshot=saved[1])
                saved=None
            for key in ('Button-1','Key-Left','Key-Right','Key-Up','Key-Down'):
                scale.bind('<'+key+'>',begin,add='+')
            scale.bind('<ButtonRelease-1>',finish,add='+')
            scale.bind('<KeyRelease>',finish,add='+')
        return scale

    def group(parent,text):
        rule(parent)
        head=ttk.Frame(parent,padding=(13,7,13,5))
        head.pack(fill='x')
        label(head,text,'Panel.').pack(side='left')
        body=ttk.Frame(parent,padding=(13,0,13,7))
        body.header=head
        body.pack(fill='x')
        return body

    footer=ttk.Frame(root,padding=(18,8))
    footer.pack(side='bottom',fill='x')
    ttk.Frame(root,style='Rule.TFrame',height=1).pack(side='bottom',fill='x')
    app.stop_button=button(footer,'Прервать',app.cancel_job.set,'Small.Quiet')
    app.progress=ttk.Progressbar(footer,mode='indeterminate',length=130)
    app.elapsed=ttk.Label(footer,style='Mono.TLabel')
    app.status_label=ttk.Label(footer,textvariable=app.status_var,style='Mono.TLabel',anchor='w',width=1)
    app.status_label.pack(side='left',fill='x',expand=True)
    content=app.content=ttk.Frame(root)
    content.pack(fill='both',expand=True)

    # Keep help inside the application so it cannot cover another window.
    tip=ttk.Label(content,style='Tip.TLabel')
    pending=None
    def hide_tip(event=None):
        nonlocal pending
        if pending is not None:
            root.after_cancel(pending)
            pending=None
        tip.place_forget()

    def hint(control,message):
        def show():
            nonlocal pending
            pending=None
            if app.worker_busy or not control.winfo_viewable():return
            tip.configure(text=message)
            x=control.winfo_rootx()-content.winfo_rootx()
            y=control.winfo_rooty()-content.winfo_rooty()
            x=min(x,content.winfo_width()-tip.winfo_reqwidth()-6)
            top=y+control.winfo_height()+5
            if top+tip.winfo_reqheight()>content.winfo_height():
                top=y-tip.winfo_reqheight()-5
            tip.place(x=max(6,x),y=top)
            tip.lift()
        def enter(event):
            nonlocal pending
            hide_tip()
            pending=root.after(500,show)
        control.bind('<Enter>',enter,add='+')
        for event in ('<Leave>','<ButtonPress>','<Unmap>','<KeyPress>'):
            control.bind(event,hide_tip,add='+')

    brand=row(content)
    label(brand,'PHOTORECT','Brand.').pack(side='left',padx=(18,0),pady=7)
    rule(brand,True)
    label(brand,f'V{VERSION}','Blue.').pack(side='left',padx=(0,22))
    app.theme_button=button(brand,'☾',lambda:toggle_theme(app),'Theme.Quiet','Сменить тему  ·  Ctrl+Shift+T')
    app.theme_button.pack(side='right',fill='y')
    root.bind('<Control-Shift-T>',lambda e:toggle_theme(app))
    app.folder_button=button(brand,'Открыть папку',lambda:app.folder.choose(),'Small.Quiet',
                             'Очередь с ручной проверкой и автосохранением  ·  Ctrl+Shift+O')
    app.folder_button.pack(side='right',padx=12)
    app.drafts_button=button(brand,'Черновики ▾',lambda:app.recovery.menu(),'Small.Quiet',
                             'Восстановить автосохранение одиночного скана')
    app.drafts_button.pack(side='right',padx=(5,0))
    app.file_var=tk.StringVar(value='Фотографии и сканы')
    app.file_label=ttk.Label(brand,textvariable=app.file_var,style='Mono.TLabel',width=1)
    app.file_label.pack(side='left',expand=True,fill='x')
    app.batch_button=button(brand,'Экспорт всех с правками',app.save_scan,'Small.Solid',
                            'Сохранить все рамки в папку. Для каждого фото применяются его правки, очистка и выбранные ИИ-эффекты.')
    rule(content)
    actions=ttk.Frame(content,padding=(18,13))
    actions.pack(fill='x')
    mod='⌘' if root.tk.call('tk','windowingsystem')=='aqua' else 'Ctrl+'
    button(actions,'Открыть фото',app.open_dialog,'Flat',f'Открыть фото или скан  ·  {mod}O').pack(side='left')
    button(actions,'Открыть проект',app.open_project_dialog,tip='Загрузить рамки и правки из файла .photorect.json').pack(side='left',padx=(7,0))
    button(actions,'Сохранить проект',app.save_project_dialog,
           tip=f'Сохранить редактируемые настройки  ·  {mod}Shift+S',photo=True).pack(side='left',padx=(7,0))
    app.undo_button=button(actions,'↶',app.undo,'Small.Quiet',tip=f'Отменить последнюю правку  ·  {mod}Z')
    app.undo_button.configure(width=3)
    app.undo_button.pack(side='left',padx=(6,0),fill='y')
    app.redo_button=button(actions,'↷',app.redo,'Small.Quiet',f'Повторить  ·  {mod}Y')
    app.redo_button.configure(width=3)
    app.redo_button.pack(side='left',padx=(2,0),fill='y')
    for b in (app.undo_button,app.redo_button):
        b.bind('<Button-3>',app.show_history)
    app.export_button=button(actions,'  Экспорт  ',app.save_image,'Solid',
                             f'Сохранить результат в выбранном формате  ·  {mod}S',photo=True)
    app.export_button.pack(side='right',fill='y',padx=(8,0))
    app.size_button=button(actions,'Размер',lambda:app.save_image(measure=True),'Small.Quiet',
                           'Рассчитать размер выбранного фото с правками без записи на диск',photo=True)
    app.size_button.configure(width=9)
    app.size_button.pack(side='right',fill='y',padx=(6,0))
    app.preferred_mode,quality=export_preferences()
    app.format_var=tk.StringVar(value=format_title(app.preferred_mode,quality))
    app.quality_var=tk.IntVar(value=quality)
    app.format_box=combo(actions,app.format_var,[],width=14)
    app.format_box.pack(side='right',fill='y')
    hint(app.format_box,'Формат экспорта. JPEG 95 подходит для повседневного сохранения.')
    app.quality_scale=tk.Scale(actions,variable=app.quality_var,from_=1,to=100,
                              orient='horizontal',showvalue=False,length=106,width=9,sliderlength=10,
                              sliderrelief='flat',bd=0,highlightthickness=1)
    app.sliders.append(app.quality_scale)
    hint(app.quality_scale,'Качество JPEG от 1 до 100. Вправо — больше деталей и крупнее файл.')

    work=ttk.Frame(content,padding=(18,1,18,14))
    work.pack(fill='both',expand=True)
    side=ttk.Frame(work,width=316)
    side.pack(side='right',fill='y',padx=(15,0))
    side.pack_propagate(False)
    tabs=row(side)
    tabs.columnconfigure((0,1,2),weight=1,uniform='pages')
    stack=ttk.Frame(side,style='Rule.TFrame',padding=(1,0,1,1))
    stack.pack(fill='both',expand=True)
    stack.rowconfigure(0,weight=1)
    stack.columnconfigure(0,weight=1)
    app.tool_page=tk.StringVar(value='Обработка')
    edit,lighting,bw,repair,clean,finish=pages=[ttk.Frame(stack) for _ in range(6)]
    app.tabs={}
    def show_page(selected):
        for page in pages:
            if page is selected:page.grid()
            else:page.grid_remove()
        if selected is bw:refresh_looks(app)
        if hasattr(app,'grading'):
            app.grading.cancel()
            if app.compare:app.view_repair('compare')
            elif app.grading.clip.get():app._draw_right()
            if selected is lighting:
                app.grading.sync()
                app.root.after_idle(app.grading.draw)
    for col,(title,page) in enumerate((('Обработка',edit),('Свет',lighting),('ЧБ',bw),('Ретушь',repair),('Очистка',clean),('Финиш',finish))):
        page.grid(row=0,column=0,sticky='nsew')
        tab=ttk.Radiobutton(tabs,text=title,variable=app.tool_page,value=title,
                            style='Page.Tab.TRadiobutton',command=lambda p=page:show_page(p))
        app.tabs[title]=tab
        tab.grid(row=col//3,column=col%3,sticky='ew',padx=(0,2 if col%3!=2 else 0),pady=(0,2))
    show_page(edit)

    geo=group(edit,'Геометрия')
    r=row(geo,2)
    r.columnconfigure((0,1),weight=1,uniform='detect')
    app.detect_button=button(r,'Найти контур',app.auto_detect,'Panel.Solid',photo=True)
    app.detect_button.grid(row=0,column=0,sticky='ew',padx=(0,3))
    app.next_button=button(r,'Другой вариант',app.next_candidate,'Panel.Flat')
    app.next_button.grid(row=0,column=1,sticky='ew',padx=(3,0))
    app.manual_button=button(r,'4 угла вручную',app.start_manual,photo=True)
    app.manual_button.grid(row=1,column=0,sticky='ew',padx=(0,3),pady=(5,0))
    app.full_frame_button=button(r,'Весь кадр',app.use_full_frame,
                                 tip='Взять весь исходный снимок без обрезки',photo=True)
    app.full_frame_button.grid(row=1,column=1,sticky='ew',padx=(3,0),pady=(5,0))
    r=row(geo,2)
    button(r,'↷ 90°',lambda:app.rotate(-1),'Turn.Quiet','Повернуть только результат вправо',photo=True).pack(side='right')
    button(r,'↶ 90°',lambda:app.rotate(1),'Turn.Quiet','Повернуть только результат влево',photo=True).pack(side='right',padx=5)
    app.curve_check=check(r,'Кривые края',app.curve_var,app._toggle_curves)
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
    app.tone_reset=button(light.header,'Сброс',app.reset_tone,'Small.Quiet',
                          'Вернуть контраст, яркость и ровный свет к исходным значениям. Фильтр ЧБ сохранится.')
    app.tone_reset.pack(side='right')
    slider(light,'Контраст',app.contrast_var,60,150,app._tone_slider)
    slider(light,'Яркость',app.brightness_var,-60,60,app._tone_slider)
    slider(light,'Ровный свет',app.illumination_var,0,100,app._tone_slider)
    r=row(light,2)
    label(r,'Цвет / ЧБ').pack(side='left',padx=(0,7))
    app.color_box=combo(r,app.color_label,list(COLOR_MODES.values()),app.change_color,17)
    app.color_box.pack(fill='x',expand=True)
    hint(app.color_box,'На вкладке «ЧБ» есть миниатюры и микшер цветов. '
                       'Фильтр действует только на выбранное фото.')
    export=group(edit,'Экспорт без ретуши')
    button(export,'Архивный оригинал',lambda:app.save_image(archive=True),'Flat',
           'Сохранить выровненный снимок в исходном цвете без ретуши и коррекции света',photo=True).pack(fill='x',pady=2)

    from grade_ui import GradePanel
    app.grading=GradePanel(app,lighting,button,hint)
    tone=group(app.grading.basic,'Свет и детали')
    for key,caption,low,description in [
        ('clahe','Местный контраст',0,'CLAHE усиливает детали на выцветших участках.'),
        ('retinex','Retinex',0,'Выравнивает освещение на разных масштабах.'),
        ('shadows','Тени',-100,'Вправо — осветлить тёмные участки.'),
        ('highlights','Света',-100,'Влево — приглушить слишком яркие участки.'),
        ('spots','Цветные пятна',0,'Для однотонных отпечатков. Ослабляет пятна, сохраняя общий оттенок бумаги.')
    ]:
        scale=slider(tone,caption,app.light_vars[key],low,100,app._tone_slider)
        if key=='spots':app.spots_scale=scale
        hint(scale,description)
    r=row(tone,3)
    app.light_preset=button(r,'Выцветшее фото',app.light_preset_apply,'Panel.Solid',photo=True)
    app.light_preset.pack(side='left',fill='x',expand=True)
    app.light_reset=button(r,'Сброс',app.reset_light,'Reset.Quiet','Обнулить пять ползунков. Мазки сохранятся.')
    app.light_reset.pack(side='right',fill='y',padx=(6,0))
    local=group(app.grading.basic,'Местная коррекция')
    app.light_toggle=ttk.Checkbutton(local,text='Кисть света',variable=app.light_brush,
                                     command=app.toggle_light_brush)
    app.light_toggle.pack(anchor='w')
    slider(local,'Радиус, %',app.light_radius,1,30)
    slider(local,'Яркость',app.light_amount,-100,100)
    slider(local,'Детали',app.light_detail,0,100)
    label(local,'Рисуй по результату. ПКМ стирает свет.\nНастройки действуют на новые мазки.','Muted.').pack(anchor='w',pady=3)
    app.remove_light=button(local,'Убрать мазки света',app.clear_light_brush,'Small.Quiet')
    app.remove_light.pack(fill='x',pady=3)
    hint(app.light_preset,'Мягкая коррекция света и контраста. Сравни результат шторкой «Сравнить».')

    looks=ttk.Frame(bw,padding=(6,6,6,2))
    looks.pack(fill='x')
    looks.columnconfigure((0,1,2),weight=1,uniform='profile')
    app.look_buttons={}
    for i,(mode,name) in enumerate(COLOR_MODES.items()):
        control=ttk.Radiobutton(looks,text='Цвет' if mode=='color' else name,
                                variable=app.color_label,value=name,compound='top',
                                command=app.change_color,style='Look.Tab.TRadiobutton')
        control.grid(row=i//3,column=i%3,padx=1,pady=1,sticky='ew')
        app.look_buttons[mode]=control
    controls=ttk.Frame(bw,padding=(12,0,12,0))
    controls.pack(fill='x')
    app.bw_scale=slider(controls,'Сила фильтра',app.bw_strength,0,100,app._tone_slider)
    hint(app.bw_scale,'При нуле останется нейтральная чёрно-белая основа. Микшер действует отдельно.')
    rule(bw)
    mixer=ttk.Frame(bw,padding=(12,4,12,0))
    mixer.pack(fill='x')
    r=row(mixer,1)
    label(r,'Микшер ЧБ','Panel.').pack(side='left')
    app.bw_reset=button(r,'Сброс',app.reset_bw,'Small.Quiet','Вернуть силу фильтра на 100% и обнулить микшер')
    app.bw_reset.pack(side='right')
    app.mix_scales=[]
    for var,(title,_,chip) in zip(app.bw_mix,BANDS):
        scale=slider(mixer,title,var,-100,100,app._tone_slider,chip)
        app.mix_scales.append(scale)
        hint(scale,'Влево — затемнить этот цвет исходника, вправо — осветлить. Двойной щелчок обнуляет ползунок.')
        scale.bind('<Double-Button-1>',lambda event,v=var:app.reset_bw(v))

    brush=group(repair,'Ручная ретушь')
    button(brush,'Удалить объект  •  LaMa',app.smart_remove,'Panel.Solid',
           'Выбрать лассо и заполнение LaMa. Обведи объект и нажми «После».',photo=True).pack(fill='x',pady=2)
    app.tool_buttons={}
    for tools in [('Кисть','Лассо','Ластик'),('Штамп','Лечение')]:
        r=row(brush,1)
        for col,name in enumerate(tools):
            r.columnconfigure(col,weight=1,uniform='tools')
            control=ttk.Radiobutton(r,text=name,variable=app.tool_var,value=name,
                                    style='Tool.Tab.TRadiobutton',command=lambda:app.view_repair('mask'))
            control.grid(row=0,column=col,sticky='ew',padx=1)
            app.tool_buttons[name]=control
    slider(brush,'Кисть, пикс.',app.brush_size,1,160)
    slider(brush,'Мягкость, %',app.feather_var,0,100)
    app.tool_note=label(brush,'','Muted.')
    app.tool_note.pack(anchor='w',pady=3)
    def show_tool(*_):
        tool=app.tool_var.get()
        help_text={
            'Кисть':'Закрась дефект. ПКМ стирает маску.',
            'Лассо':'Обведи объект с зажатой ЛКМ.',
            'Ластик':'Проведи по лишней части маски.',
            'Штамп':'Shift + щелчок по образцу. Копируй.',
            'Лечение':'Shift + щелчок. Тон подстроится.',
        }
        app.tool_note.configure(text=help_text[tool]+'\nМазки сразу входят в экспорт.')
    app.tool_var.trace_add('write',show_tool)
    show_tool()
    r=row(brush,3)
    label(r,'Заполнение').pack(side='left')
    combo(r,app.method_var,list(METHODS),app._repair_changed,15).pack(side='right')
    r=row(brush,2)
    label(r,'Радиус заполнения').pack(side='left')
    radius=ttk.Spinbox(r,from_=1,to=10,increment=.5,textvariable=app.radius_var,width=6,
                       command=app._repair_changed)
    radius.pack(side='right')
    radius.bind('<Return>',lambda e:app._repair_changed())
    app.method_var.trace_add('write',lambda *_:radius.state(
        ['disabled' if METHODS.get(app.method_var.get()) in ('biharmonic','lama') else '!disabled']))
    r=row(brush,3)
    button(r,'Другой метод',app.next_repair_method,'Small.Quiet',photo=True).pack(side='left',fill='x',expand=True)
    app.strokes_button=button(r,'Мазки',app.manage_strokes,'Small.Quiet','Посмотреть или удалить отдельные мазки')
    app.strokes_button.pack(side='left',padx=5)
    app.reset_repairs=button(r,'Сбросить всё',app.clear_repairs,'Small.Quiet','Удалить мазки, автоматическую маску и шумоподавление')
    app.reset_repairs.pack(side='right')

    detect=group(clean,'Царапины и пыль')
    r=row(detect)
    for title,var in [('Царапины',app.lines_var),('Пыль',app.dust_var)]:
        ttk.Checkbutton(r,text=title,variable=var).pack(side='left',padx=(0,12))
    check(detect,'Детектор Microsoft • ИИ',app.ai_lines_var)
    r=row(detect,2)
    label(r,'Защита лиц').pack(side='left')
    combo(r,app.protect_var,['Глаза и рот','Всё лицо','Выкл.'],width=13).pack(side='right')
    slider(detect,'Чувствительность',app.sensitivity_var,0,100)
    r=row(detect,2)
    app.find_defects=button(r,'Найти дефекты',app.auto_scratch,'Panel.Solid')
    app.find_defects.pack(side='left',fill='x',expand=True)
    app.reset_defects=button(r,'Сброс',app.clear_auto,'Reset.Quiet','Убрать только автоматическую маску')
    app.reset_defects.pack(side='right',fill='y',padx=(6,0))
    app.apply_defects=button(detect,'Применить очистку',app.apply_auto,'Panel.Solid')
    app.apply_defects.pack(fill='x',pady=2)
    app.defect_note=label(detect,'','Muted.')
    app.defect_note.pack(anchor='w')
    noise=group(clean,'Шумоподавление • SCUNet')
    slider(noise,'Сила, %',app.noise_var,0,100)
    r=row(noise,2)
    app.noise_apply=button(r,'Применить шумоподавление',app.apply_noise,'Panel.Flat')
    app.noise_apply.pack(side='left',expand=True,fill='x')
    app.noise_reset=button(r,'Сброс',lambda:app.apply_noise(0),'Reset.Quiet','Отключить шумоподавление')
    app.noise_reset.pack(side='right',fill='y',padx=(6,0))
    app.noise_note=label(noise,'','Muted.')
    app.noise_note.pack(anchor='w')
    ai=group(clean,'Локальная обработка')
    app.ai_label=tk.StringVar(value='Сведения о моделях ИИ' if app.ai_lines_var.get() else 'Установить модели ИИ')
    ttk.Button(ai,textvariable=app.ai_label,command=app.install_ai,style='Quiet.TButton').pack(fill='x')


    fade=group(finish,'Выцветший снимок')
    slider(fade,'Восстановить',app.fade_var,0,100,app._tone_slider)
    r=row(fade,3)
    button(r,'Автоуровни',app.recover_faded,'Panel.Flat',photo=True).pack(side='left',fill='x',expand=True)
    app.fade_reset=button(r,'Сброс',app.reset_fade,'Reset.Quiet','Отключить восстановление выцветшего снимка')
    app.fade_reset.pack(side='right',fill='y',padx=(6,0))
    label(fade,'Свет и контраст. Действует и при\nобычном экспорте.','Muted.').pack(anchor='w',pady=2)
    final=group(finish,'ИИ-копия и экспорт всех')
    app.scan_scale=slider(final,'Детали скана, %',app.scan_strength,0,100)
    hint(app.scan_scale,'SCUNet снижает зерно, затем усиливается местный контраст. Начни с 60%.')
    app.face_scale=slider(final,'Все лица, %',app.face_strength,0,100)
    app.face_button=button(final,'Выбрать лица',app.choose_faces,photo=True)
    app.face_button.pack(fill='x',pady=2)
    check(final,'Раскрасить • DDColor',app.colorize_var,lambda:app.finish_flag('colorize',app.colorize_var))
    check(final,'Увеличить ×2 • Real-ESRGAN',app.upscale_var,lambda:app.finish_flag('upscale',app.upscale_var))
    label(final,'GFPGAN может изменить черты лица.\nНоль отключает восстановление.','Muted.').pack(anchor='w',pady=5)
    app.finish_button=button(final,'Просмотр и сохранение',app.finish_copy,'Panel.Solid',
                             'Выбери один или несколько эффектов для ИИ-копии.')
    app.finish_button.pack(fill='x',pady=4)
    label(final,'При первом запуске загрузятся\nтолько выбранные модели.','Muted.').pack(anchor='w',pady=2)
    glare=group(repair,'Блики')
    button(glare,'Добавить второй кадр',app.add_glare_photo,'Flat',photo=True).pack(fill='x',pady=2)
    app.glare_check=check(glare,'Применять второй кадр',app.glare_var,app._toggle_glare)


    area=app.view_area=ttk.Frame(work)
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
            app.result_pane=pane
            zoom=combo(head,app.zoom_var,['Вписать','100%','200%'],app._draw_right,8)
            zoom.pack(side='right',padx=2)
            hint(zoom,'Колесо меняет масштаб под курсором. Зажми среднюю кнопку мыши, чтобы двигать фото.')
            app.expand_button=button(head,'Развернуть',app.toggle_result,'Small.Quiet',
                                     'Скрыть или показать оригинал  ·  F6')
            app.expand_button.pack(side='right',padx=2)
        else:
            app.original_pane=pane
            app.frame_menu=button(head,'Рамки ▾',app.frames_menu,'Small.Quiet','Добавить или удалить фото на скане',photo=True)
            app.frame_menu.pack(side='right',padx=3)
            app.count_var=tk.StringVar()
            ttk.Label(head,textvariable=app.count_var,style='Blue.TLabel').pack(side='right',padx=12)
        rule(pane)
        canvas=tk.Canvas(pane,highlightthickness=0,width=1,height=1,cursor='crosshair')
        canvas.pack(fill='both',expand=True)
        if col:app.right_canvas=canvas
        else:app.left_canvas=canvas
        rule(pane)
        if col:
            controls=ttk.Frame(pane,padding=(5,4))
            controls.pack(fill='x')
            app.view_buttons={}
            for title,mode in [('До','before'),('Маска','mask'),('После','after'),('Сравнить','compare')]:
                control=button(controls,title,lambda m=mode:app.view_repair(m),'Small.Quiet')
                control.pack(side='left',fill='x',expand=True,padx=1)
                app.view_buttons[mode]=control
        else:
            actions=ttk.Frame(pane,padding=(5,4))
            actions.pack(fill='x')
            app.edge_button=button(actions,'Уточнить границы',app.review_edges,'Small.Quiet',
                                   'Перебрать варианты рамки выбранного фото')
            app.edge_button.pack(side='left',fill='x',expand=True,padx=(0,4))
            app.two_button=button(actions,'По двум сторонам',app.start_sides,'Small.Quiet',
                                  'Закрепить два края. Ctrl + щелчок меняет выбранные стороны.')
            app.two_button.pack(side='left',fill='x',expand=True)
            app.side_mode=button(actions,'По точкам',lambda:app.side_action('toggle_points'),'Small.Quiet')
            app.side_cancel=button(actions,'Отмена',lambda:app.side_action('cancel'),'Small.Quiet')
            app.side_ok=button(actions,'Взять пару',lambda:app.side_action('accept'),'Small.Solid')

    # One open target covers the entire preview until a file loads successfully.
    welcome=app.welcome=tk.Canvas(area,highlightthickness=1,highlightbackground=app.palette.line,
                                  cursor='hand2',width=1,height=1)
    welcome.place(relwidth=1,relheight=1)
    welcome.bind('<Configure>',lambda event:draw_welcome(app))
    welcome.bind('<Button-1>',lambda event:app.open_dialog())
    refresh_theme(app)
