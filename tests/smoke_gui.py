"""GUI smoke test; run using xvfb-run -a python tests/smoke_gui.py"""
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from photo_cleaner import PhotoRectApp
import photo_core
import studio_ui
import retouch
import tkinter as tk
import cv2
import numpy as np
import time
from tkinter import messagebox

errors=[]
messagebox.showerror=lambda *a,**kw:errors.append(a)

def wait():
    deadline=time.monotonic()+60
    while app.worker_busy:
        root.update()
        time.sleep(.01)
        assert time.monotonic()<deadline
    root.update()
    assert not errors, errors
from types import SimpleNamespace

photo=np.full((920,1330,3),90,np.uint8)
q=np.float32([[134,108],[1186,89],[1230,823],[115,838]])
cv2.fillConvexPoly(photo,q.astype('int32'),(222,218,209))
cv2.polylines(photo,[q.astype('int32')],True,(38,33,35),7)
cv2.putText(photo,'FAMILY ARCHIVE', (270,230), cv2.FONT_HERSHEY_SIMPLEX,1.6,(85,80,79),4)
cv2.circle(photo,(650,505),165,(160,157,158),-1)
cv2.circle(photo,(600,475),12,(30,30,30),-1)
cv2.circle(photo,(700,475),12,(30,30,30),-1)
cv2.line(photo,(580,570),(715,570),(80,77,74),3)
cv2.line(photo,(180,330),(1170,460),(248,248,250),3)

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'photo.png'
    photo_core.save_lossless(path,photo)
    studio_ui.PREFERENCE=Path(tmp)/'theme.txt'
    root=tk.Tk();app=PhotoRectApp(root)
    root.geometry('1000x690')
    root.update_idletasks();root.update()
    app.load_photo(str(path))
    wait()
    root.update_idletasks();root.update()
    assert app.border_candidates
    assert not app.welcome.winfo_ismapped()
    before=app.quad.copy()
    for palette in (studio_ui.DARK,studio_ui.LIGHT):
        app.theme_button.invoke()
        root.update()
        assert app.palette==studio_ui.initial_palette()==palette
        assert app.left_canvas.cget('background')==palette.well
        assert np.array_equal(before,app.quad)
    # All three affected corners stay labelled while the pointer moves.
    from angle_hint import angle_degrees
    canvas=app.left_canvas
    for i in range(4):
        if i%2==0:app.theme_button.invoke()
        root.update()
        x0,y0,scale,*_=app.left_mapping
        x,y=app.quad[i]*scale+[x0,y0]
        app._corner_start(SimpleNamespace(x=x,y=y))
        for amount in (.08,.17):
            tx,ty=(app.quad.mean(axis=0)*scale+[x0,y0]-[x,y])*amount
            event=SimpleNamespace(x=x+tx,y=y+ty)
            app._corner_drag(event)
            native=app._full_quad()
            boxes=[canvas.bbox('magnification')]
            for j in range(4):
                tag=f'angle-{j}'
                if (j-i)%4==2:
                    assert not canvas.find_withtag(tag)
                    continue
                value=angle_degrees(native[j-1],native[j],native[(j+1)%4])
                expected=f'№{j+1}  {value:.1f}°'.replace('.',',')
                assert any(canvas.itemcget(k,'text').startswith(expected)
                           for k in canvas.find_withtag(tag) if canvas.type(k)=='text')
                l,t,r,b=canvas.bbox(tag)
                assert 0<=l<r<=canvas.winfo_width() and 0<=t<b<=canvas.winfo_height()
                assert all(r<x1 or l>x2 or b<y1 or t>y2 for x1,y1,x2,y2 in boxes)
                boxes.append((l,t,r,b))
        app._corner_finish(event)
        assert sum(canvas.type(k)=='text' for k in canvas.find_withtag('angle'))==1
        app.undo()
        assert np.array_equal(app.quad,before)
    app.ratio_var.set('Свои пропорции')
    root.update()
    assert app.batch_button.winfo_rooty()+app.batch_button.winfo_height() <= root.winfo_rooty()+root.winfo_height()
    app.ratio_var.set('По контуру')
    app.next_candidate()
    assert app.candidate_index==1
    app.auto_detect()
    wait()
    assert app.candidate_index==0
    app.start_manual()
    assert app.manual_active
    mapping=app.left_mapping
    x0,y0,scale,*_=mapping
    for xy in q:
        app._corner_start(SimpleNamespace(x=round(x0+xy[0]*scale),y=round(y0+xy[1]*scale)))
    assert not app.manual_active
    assert len(app.manual_points)==0
    assert max(np.linalg.norm(app.quad-q,axis=1))<6
    root.update_idletasks();root.update()
    assert app.src_full is not None
    assert app.working_preview is not None
    app.zoom_var.set('100%');app._draw_right();wait()
    result=app.full_base
    app.zoom_var.set('Вписать');app._draw_right()
    assert result.shape[0]>100 and result.shape[1]>100
    app.strokes=[{'kind':'paint','points':[[.17,.36],[.80,.52]],'radius':.002}]
    app.show_repair_var.set(True)
    app._draw_right();root.update_idletasks();root.update()
    project_path=Path(tmp)/'demo.photorect.json'
    photo_core.save_project(project_path,app._project_data(project_path))
    app.load_project_file(str(project_path));wait();root.update_idletasks();root.update()
    assert len(app.strokes)==1
    if retouch.available():
        app.method_var.set('Бигармоника')
        app._repair_changed()
        wait()
        assert app.preview_repaired is not None
    app.zoom_var.set('100%');app._draw_right();wait();root.update_idletasks();root.update()
    assert app.full_repaired.shape==result.shape
    assert app.right_mapping is not None and app.right_mapping[2]==1
    app.zoom_var.set('Вписать');app._draw_right();root.update_idletasks();root.update()
    export=Path(tmp)/'export.tiff'
    from tkinter import filedialog
    filedialog.asksaveasfilename=lambda **kwargs:str(export)
    app.format_var.set(photo_core.FORMATS['tiff'][0])
    app.save_image()
    wait()
    assert export.exists()
    print('GUI smoke OK; TIFF output',app.full_repaired.shape)
    # Scan edits survive switching, saving and reopening the project.
    sheet=np.full((920,1240,3),245,np.uint8)
    sheet[50:840,35:590]=80
    sheet[60:850,630:1190]=120
    photo_core.save_lossless(path,sheet)
    app.load_photo(str(path))
    assert app.worker_busy
    wait()
    assert len(app.border_candidates)==2
    # Selecting a local edge never cycles to another numbered photo.
    assert app.edge_button.winfo_ismapped() and app.two_button.winfo_ismapped()
    unchanged=app.border_candidates[1].corners.copy()
    # Start off the true boundary to ensure a second reliable option.
    app.quad=app.quad+np.float32([[6,6],[-6,6],[-6,-6],[6,-6]])
    original=app.quad.copy()
    app.edge_button.invoke()
    wait()
    assert app._edge_position()[2]==1
    assert not np.array_equal(original,app.quad)
    for _ in range(len(app._edge_position()[0])-1):
        app.edge_button.invoke()
        assert not app.worker_busy
        wait()
    assert np.array_equal(original,app.quad)
    assert np.array_equal(unchanged,app.border_candidates[1].corners)
    assert app.candidate_index==0
    assert not any(isinstance(w,tk.Toplevel) for w in root.winfo_children())
    def edge_event(i,state=0):
        x0,y0,s,*_=app.left_mapping
        x,y=(app.quad[i]+app.quad[(i+1)%4])*.5*s+[x0,y0]
        return SimpleNamespace(x=x,y=y,state=state)
    app.two_button.invoke()
    wait()
    assert app.side_editor.auto
    app.side_ok.invoke()
    wait()
    assert app.side_editor.mode=='adjust'
    app.side_cancel.invoke()
    wait()
    assert np.array_equal(original,app.quad)
    app.two_button.invoke()
    wait()
    for i in [3,1]:
        e=edge_event(i,4)
        app.left_canvas.event_generate('<ButtonPress-1>',x=round(e.x),y=round(e.y),state=4)
        app.left_canvas.event_generate('<ButtonRelease-1>',x=round(e.x),y=round(e.y),state=4)
        root.update()
    assert app.side_editor.selected==[3,1]
    assert app.side_editor.mode=='adjust'
    e=edge_event(2)
    app._corner_start(e)
    drag=SimpleNamespace(x=e.x,y=e.y-33)
    app._corner_drag(drag)
    app._corner_finish(drag)
    assert app.quad[2,1]<original[2,1]-50
    assert np.allclose(original[:,0],app.quad[:,0],atol=2)
    app.side_ok.invoke()
    wait()
    assert app.candidate_index==0 and app.side_editor is None
    assert np.array_equal(unchanged,app.border_candidates[1].corners)
    app.undo()
    wait()
    assert np.array_equal(original,app.quad)
    app.quad[0]+=3
    changed=app.quad.copy()
    app.next_candidate()
    app.next_candidate()
    assert np.allclose(app.quad,changed)
    app.next_candidate()
    photo_core.save_project(project_path,app._project_data(project_path))
    app.load_project_file(str(project_path))
    wait()
    assert app.candidate_index==1
    assert np.allclose(app.border_candidates[0].corners,changed)
    filedialog.askdirectory=lambda **kwargs:tmp
    app.format_var.set(photo_core.FORMATS['lossless'][0])
    app.save_scan()
    wait()
    assert len(list(Path(tmp).glob('*.jpg')))==2
    app.auto_scratch()
    wait()
    assert app.auto_mask_enabled
    app.rotate(1)
    wait()
    assert app.rotate_count==1
    app.undo()
    wait()
    assert app.rotate_count==0
    print('GUI scan OK')
    # Two visible adjacent sides, two sides beyond the scan. The blue disk
    # must stay round in the exported TIFF even with a prior 1:1 selection.
    image=np.full((930,1390,3),230,np.uint8)
    image[70:900,100:1300]=(253,252,249)
    image[96:874,126:1274]=(194,206,218)
    cv2.circle(image,(625,395),150,(46,93,139),-1,lineType=cv2.LINE_AA)
    cv2.putText(image,'1958',(185,205),cv2.FONT_HERSHEY_SIMPLEX,2.1,(64,74,83),4,cv2.LINE_AA)
    matrix=cv2.getRotationMatrix2D((600,400),-9.,1.)
    crop=cv2.warpAffine(image,matrix,(1110,760),borderValue=(70,70,70))
    outside=cv2.warpAffine(np.pad(np.ones((830,1200),np.uint8),((70,30),(100,90))),matrix,(1110,760),flags=cv2.INTER_NEAREST)
    crop[outside==0]=74
    photo_core.save_lossless(path,crop)
    app.load_photo(str(path))
    wait()
    assert not app._is_scan()
    app.ratio_var.set('1:1')
    app.two_button.invoke()
    wait()
    app.side_mode.invoke()
    root.update()
    for pt in [[225,70,1],[1000,70,1],[100,155,1],[100,765,1]]:
        x0,y0,scale,*_=app.left_mapping
        x,y=(matrix@pt)*scale+[x0,y0]
        app._corner_start(SimpleNamespace(x=x,y=y))
    root.update()
    assert app.side_editor.mode=='adjust',app.status_var.get()
    assert set(app.side_editor.selected)=={0,3}
    x,y=app.quad[0]*scale+[x0,y0]
    app._left_hover(SimpleNamespace(x=x,y=y))
    assert app.left_canvas.bbox('angle')
    app.side_ok.invoke()
    wait()
    assert app.ratio_var.get()=='По контуру'
    x0,y0,scale,*_=app.left_mapping
    for vertex in app.quad:
        x,y=vertex*scale+[x0,y0]
        app._left_hover(SimpleNamespace(x=x,y=y))
        canvas=app.left_canvas
        assert any('90,0°' in canvas.itemcget(i,'text') for i in canvas.find_withtag('angle')
                   if canvas.type(i)=='text')
        a,b,c,d=canvas.bbox('angle')
        assert min(a,b)>=0 and c<=canvas.winfo_width() and d<=canvas.winfo_height()
    export=Path(tmp)/'clipped.tiff'
    filedialog.asksaveasfilename=lambda **kwargs:str(export)
    app.format_var.set(photo_core.FORMATS['tiff'][0])
    app.save_image()
    wait()
    pixels=photo_core.load_rgb(export)
    x,y,w,h=cv2.boundingRect(np.uint8(pixels[:,:,2].astype(int)-pixels[:,:,0]>65))
    print('export:',pixels.shape,'circle:',w,h)
    assert abs(w-h)<=1 and 299<=w<=303
    root.destroy()
