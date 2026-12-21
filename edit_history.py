"""Describe undo checkpoints without comparing image buffers."""
import tkinter as tk


def change(before,after):
    if before.get('layout') or len(before['candidates'])!=len(after['candidates']):
        return 'Разметка скана'
    if before['index']!=after['index']:
        return 'Выбор кадра'
    if before['turns']!=after['turns']:
        return 'Поворот'
    if before['quad']!=after['quad'] or before['curves']!=after['curves']:
        return 'Границы'
    a,b=before['edits'],after['edits']
    for key,title in [('variant','Вариант обработки'),('color_mode','Фильтр ЧБ'),('bw_mix','Микшер ЧБ'),
                      ('bw_strength','Сила ЧБ'),('light','Свет и цвет'),('contrast','Контраст'),
                      ('brightness','Яркость'),('illumination','Ровный свет'),('fade','Выцветание'),
                      ('strokes','Ретушь'),('auto_approved','Применение очистки'),('auto','Поиск дефектов'),
                      ('noise','Шумоподавление'),('ratio','Пропорции'),('face_levels','Лица'),
                      ('scan_strength','Детали скана'),('face_strength','Лица'),('colorize','Колоризация'),('upscale','Увеличение')]:
        if a.get(key)!=b.get(key):return title
    return 'Редактирование'


def history_menu(app,event):
    current=len(app.undo_stack)
    timeline=app.undo_stack+[app._snapshot()]+list(reversed(app.redo_stack))
    menu=tk.Menu(app.root,tearoff=False,bg=app.palette.bg,fg=app.palette.ink,
                 activebackground=app.palette.blue,activeforeground=app.palette.bg)
    def jump(index):
        for remaining in range(abs(index-current),0,-1):
            app._restore_state(redo=index>current,render=remaining==1)
    for i,item in enumerate(timeline):
        title=change(timeline[i-1],item) if i else 'Начало истории'
        marker='●' if i==current else '  '
        menu.add_command(label=f'{marker}  {i:02d}   {title}',command=lambda n=i:jump(n),
                         state='disabled' if i==current else 'normal')
    x,y=(event.x_root,event.y_root) if event else (app.frame_menu.winfo_rootx(),app.frame_menu.winfo_rooty())
    if hasattr(app,'history_popup'):app.history_popup.destroy()
    app.history_popup=menu
    menu.tk_popup(x,y)
