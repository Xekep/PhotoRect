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
    import recovery
    recovery.drafts=lambda:studio_ui.PREFERENCE.parent/'drafts'
    root=tk.Tk();app=PhotoRectApp(root)
    root.geometry('1000x690')
    root.update_idletasks();root.update()
    assert app.undo_button.instate(['disabled']) and app.export_button.instate(['disabled'])
    assert app.format_var.get()=='JPEG 95' and app.quality_scale.winfo_ismapped()
    assert app.size_button.instate(['disabled'])
    for quality in (92,95,98,100):
        app.format_var.set(f'JPEG {quality}')
        assert app.quality_var.get()==quality
    app.quality_scale.set(93)
    root.update()
    assert app.format_var.get()=='JPEG 93'
    sixteen=photo.astype(np.uint16)*257
    app._install_source(path,sixteen,sixteen)
    root.update()
    assert app._format()[0]=='png' and not app.quality_scale.winfo_ismapped()
    app.load_photo(str(path))
    wait()
    root.update_idletasks();root.update()
    assert app.border_candidates
    assert app.export_button.instate(['!disabled']) and app.undo_button.instate(['disabled'])
    assert app.format_var.get()=='JPEG 93'
    app.size_button.invoke()
    wait()
    assert app._packed_export is not None and app.size_button['text'].endswith('Б')
    app.quality_var.set(92)
    assert app._packed_export is None and app.size_button['text']=='Размер'
    app.size_button.invoke()
    wait()
    encoded=bytes(app._packed_export[0])
    from tkinter import filedialog
    from unittest.mock import patch
    with patch.object(filedialog,'asksaveasfilename',return_value=str(Path(tmp)/'test.jpeg')) as dialog:
        app.export_button.invoke()
        wait()
        assert studio_ui.size_text(len(encoded)) in dialog.call_args.kwargs['title']
        assert (Path(tmp)/'test.jpeg').read_bytes()==encoded
    app.tabs['ЧБ'].invoke()
    app.colorize_var.set(True)
    frame_before=app.corrected_preview
    app.look_buttons['portrait'].invoke()
    wait()
    assert app.corrected_preview is frame_before
    assert app._packed_export is None and not app.colorize_var.get()
    assert app.color_box.get()=='Портрет' and app.working_preview.ndim==2
    assert all(btn.image.width()==82 for btn in app.look_buttons.values())
    assert app.mix_scales[1].cget('state')=='normal'
    app.bw_mix[1].set(47)
    app.bw_strength.set(70)
    app.reset_bw()
    assert app._mono_settings()==photo_core.MonoSettings('portrait')
    app.undo()
    wait()
    assert app.bw_mix[1].get()==47 and app.bw_strength.get()==70
    app.undo()
    wait()
    assert app.color_mode=='color' and app.colorize_var.get()
    app.colorize_var.set(False)
    assert app.working_preview.ndim==3 and app.mix_scales[1].cget('state')=='disabled'
    assert app.tone_reset.instate(['disabled']) and app.light_reset.instate(['disabled'])
    assert app.fade_reset.instate(['disabled']) and app.finish_button.instate(['disabled'])
    app.scan_strength.set(75)
    assert app.finish_button.instate(['!disabled']) and app._edits()['scan_strength']==75
    app.scan_strength.set(0)
    assert app.finish_button.instate(['disabled'])
    app.upscale_var.set(True)
    assert app.finish_button.instate(['!disabled'])
    app.upscale_var.set(False)
    app.fade_var.set(80)
    app.contrast_var.set(125)
    app.tone_reset.invoke()
    assert app.contrast_var.get()==100 and app.fade_var.get()==80
    app.fade_reset.invoke()
    assert app.fade_var.get()==0 and app.fade_reset.instate(['disabled'])
    app.undo()
    app.undo()
    app.contrast_var.set(100)
    app.fade_var.set(0)
    app._tone_changed()
    normal_width=app.right_canvas.winfo_width()
    for tab in app.tabs.values():
        tab.invoke()
        root.update()
        assert tab.instate(['selected'])
        assert tab.winfo_width()>=90 and tab.cget('image')
    assert len({b.winfo_y() for b in app.tabs.values()})==2
    app.tabs['Ретушь'].invoke()
    root.update()
    for name,button in app.tool_buttons.items():
        button.invoke()
        assert button.instate(['selected']) and app.tool_var.get()==name
        assert app.show_mask_var.get()
    app.tool_buttons['Кисть'].invoke()
    app.expand_button.invoke()
    root.update()
    assert app.expanded and not app.left_canvas.winfo_ismapped()
    assert app.right_canvas.winfo_width()>normal_width*1.9
    app.view_buttons['compare'].invoke()
    wait()
    app.expand_button.invoke()
    app.tabs['Обработка'].invoke()
    root.update()
    assert app.compare and app.left_canvas.winfo_ismapped()
    assert app.right_canvas.winfo_width()==normal_width
    app.view_buttons['mask'].invoke()
    app._draw_both()
    # Local light is separate from the repair mask and uses normalized photo coordinates.
    app.tabs['Свет'].invoke()
    root.update()
    app.light_preset.invoke()
    assert app.light_vars['clahe'].get()>0 and app.light_reset.instate(['!disabled'])
    app.light_toggle.invoke()
    x0,y0,s,ox,oy,w,h=app.right_mapping
    e=SimpleNamespace(x=round(x0+w*s*.3),y=round(y0+h*s*.45),num=1,state=0)
    app._paint_start(e)
    app._paint_finish(e)
    assert not app.strokes and len(app.light_strokes)==1
    assert app.remove_light.instate(['!disabled'])
    assert app._plan(True).tone[-1]['brush']==app.light_strokes
    data=app._project_data(path.with_suffix('.json'))
    assert data['light']['brush']==app.light_strokes
    app.remove_light.invoke()
    assert not app.light_strokes
    app.undo()
    assert len(app.light_strokes)==1
    app.undo()
    app.undo()
    assert not app.light_strokes and not app._light_data()
    app.light_toggle.invoke()
    app.tabs['Обработка'].invoke()
    root.update()
    # A drag is a single history entry, even if the preview refreshed mid-drag.
    brightness=app.sliders[1]
    brightness.event_generate('<ButtonPress-1>',x=brightness.winfo_width()//2,y=5)
    brightness.set(8)
    brightness.set(15)
    brightness.event_generate('<ButtonRelease-1>',x=brightness.winfo_width()//2,y=5)
    root.update()
    assert len(app.undo_stack)==1 and app.undo_button.instate(['!disabled'])
    app.undo_button.invoke()
    assert app.brightness_var.get()==0 and app.undo_button.instate(['disabled'])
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
    straight = photo_core.load_rgb(export)
    source,work,quad=app.src_full,app.src_work,app.quad.copy()
    app.rotate(-1)
    wait()
    assert app.src_full is source and app.src_work is work and np.array_equal(app.quad,quad)
    app.save_image()
    wait()
    assert np.array_equal(photo_core.load_rgb(export),np.rot90(straight,-1))
    # Start on an off-centre detail with an uncached rotated result. The
    # asynchronous full-size render must retain the initial wheel coordinates.
    app.full_base=app.full_repaired=None
    x0,y0=app.right_mapping[:2]
    dw,dh=app.right_image.width(),app.right_image.height()
    x,y=x0+dw//3,y0+dh*2//3
    target=(int((x+.5-x0)*straight.shape[0]/dw),int((y+.5-y0)*straight.shape[1]/dh))
    for delta,zoom in ((120,1),(120,2),(-120,1)):
        app.right_canvas.event_generate('<MouseWheel>',x=x,y=y,delta=delta)
        wait()
        assert app.right_mapping[2]==zoom
        assert app._pixel(app.right_mapping,x,y)==target
    app._wheel_zoom(SimpleNamespace(x=x,y=y),-1)
    wait()
    assert app.zoom_var.get()=='Вписать'
    app.zoom_var.set('100%')
    app._draw_right()
    wait()
    x0,y0,scale,sx,sy,width,height=app.right_mapping
    assert (width,height)==straight.shape[:2]
    pt=app._normalized(app.right_mapping,x0+30,y0+40)
    np.testing.assert_allclose(pt,[(sy+40)/(height-1),1-(sx+30)/(width-1)])
    app._paint_start(SimpleNamespace(x=x0+30,y=y0+40,state=1,num=1))
    np.testing.assert_allclose(app.clone_anchor,pt)
    app.zoom_var.set('Вписать')
    app._draw_right()
    photo_core.save_project(project_path,app._project_data(project_path))
    app.load_project_file(str(project_path))
    wait()
    assert app.rotate_count==3 and app.src_full.shape==source.shape
    app.zoom_var.set('100%')
    app._draw_right()
    wait()
    app.zoom_var.set('Вписать')
    app._draw_right()
    print('GUI smoke OK; TIFF output',app.full_repaired.shape)
    # Scan edits survive switching, saving and reopening the project.
    sheet=np.full((920,1240,3),245,np.uint8)
    sheet[50:840,35:590]=80
    sheet[60:850,630:1190]=120
    sheet[400:403,820:823]=255  # real dust candidate on the second print
    photo_core.save_lossless(path,sheet)
    app.load_photo(str(path))
    assert app.worker_busy
    wait()
    assert len(app.border_candidates)==2
    # The offline smoke test uses classical detection even if AI is installed.
    app.ai_lines_var.set(False)
    app.protect_var.set('Выкл.')
    app.method_var.set('Telea')
    app.find_defects.invoke()
    wait()
    assert not app.auto_mask_enabled and app.apply_defects.instate(['disabled'])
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
    assert app.expand_button.instate(['disabled'])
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
    # Slightly overlapping prints. Squaring the top/right edges increases
    # the initial overlap even before the first mouse move.
    from dataclasses import replace
    old_frames=app.border_candidates
    upper=np.float32([[0,10],[810,25],[802,489],[0,462]])
    lower=np.float32([[9,464],[530,474],[530,910],[0,910]])
    app.border_candidates=[replace(f,corners=q) for f,q in zip(old_frames,[upper,lower])]
    app.quad=upper.copy()
    app._recompute_preview()
    for manual in (False,True):
        app.two_button.invoke()
        wait()
        assert app.side_editor.auto==(0,1)
        if manual:
            for side in (0,1):
                e=edge_event(side,4)
                app._corner_start(e)
                app._corner_finish(e)
        e=edge_event(2,4 if manual else 0)
        app._corner_start(e)
        drag=SimpleNamespace(x=e.x,y=e.y+32)
        app._corner_drag(drag)
        app._corner_finish(drag)
        wait()
        assert app.side_editor.mode=='adjust' and app.side_editor.selected==[0,1]
        assert cv2.intersectConvexConvex(app.quad,lower)[0]>.12*cv2.contourArea(lower)
        locked=app.quad[1].copy()
        e=edge_event(3)
        app._corner_start(e)
        drag=SimpleNamespace(x=e.x+20,y=e.y)
        app._corner_drag(drag)
        app._corner_finish(drag)
        assert app.quad[3,0]>40
        np.testing.assert_allclose(app.quad[1],locked,atol=.01)
        np.testing.assert_array_equal(app.border_candidates[1].corners,lower)
        app.side_cancel.invoke()
        wait()
        np.testing.assert_array_equal(app.quad,upper)
    app.border_candidates=old_frames
    app.quad=original.copy()
    app._recompute_preview()
    app.quad[0]+=3
    changed=app.quad.copy()
    app.next_candidate()
    app.next_candidate()
    assert np.allclose(app.quad,changed)
    app.rotate(-1)
    app.next_candidate()
    wait()
    assert app.rotate_count==0
    photo_core.save_project(project_path,app._project_data(project_path))
    app.load_project_file(str(project_path))
    wait()
    assert app.candidate_index==1
    assert np.allclose(app.border_candidates[0].corners,changed)
    filedialog.askdirectory=lambda **kwargs:tmp
    app.format_var.set(photo_core.FORMATS['lossless'][0])
    app.save_scan()
    wait()
    saved=sorted(Path(tmp).glob('*.jpg'))
    assert len(saved)==2
    for i,frame in enumerate(app._scan_frames()):
        expected=photo_core.rectify(sheet,frame.corners)
        if i==0:expected=np.rot90(expected,-1)
        np.testing.assert_array_equal(photo_core.load_rgb(saved[i]),expected)
    app.tabs['ЧБ'].invoke()
    app.look_buttons['film'].invoke()
    app.bw_mix[1].set(-38)
    app.bw_strength.set(64)
    app._tone_changed()
    settings=app._mono_settings()
    bw_project=Path(tmp)/'bw.json'
    photo_core.save_project(bw_project,app._project_data(bw_project))
    app.load_project_file(str(bw_project))
    wait()
    assert app._mono_settings()==settings and app.batch_button.winfo_ismapped()
    bw_folder=Path(tmp)/'bw'
    bw_folder.mkdir()
    with patch.object(filedialog,'askdirectory',return_value=str(bw_folder)):
        app.save_scan()
        wait()
    for i,path in enumerate(saved):
        expected=photo_core.load_rgb(path)
        if i==1:expected=photo_core.convert_color(expected,settings)
        np.testing.assert_array_equal(photo_core.load_rgb(bw_folder/path.name),expected)
    app.load_project_file(str(project_path))
    wait()
    assert app.color_mode=='color'
    app.tabs['Очистка'].invoke()
    app.auto_scratch()
    wait()
    assert app.auto_mask_enabled and app.auto_mask_full.any()
    assert app.find_defects['style']=='Panel.Flat.TButton' and app.apply_defects['style']=='Panel.Solid.TButton'
    assert app.apply_defects.instate(['!disabled'])
    assert 'только в предпросмотре' in app.defect_note.cget('text')
    before_apply_height=app.right_canvas.winfo_height()
    app.view_repair('after')
    wait()
    assert app._plan(export=True).mask is None
    app.apply_defects.invoke()
    wait()
    assert app.apply_defects.instate(['disabled'])
    assert app._plan(export=True).mask is app.auto_mask_full
    assert app.show_repair_var.get() and not app.show_mask_var.get()
    assert 'войдёт в экспорт' in app.defect_note.cget('text')
    assert app.right_canvas.winfo_height()==before_apply_height
    assert np.any(app.full_repaired!=app.full_base)
    applied=app.full_repaired.copy()
    export=Path(tmp)/'cleaned.png'
    app.format_var.set(photo_core.FORMATS['png'][0])
    app.save_image()
    wait()
    np.testing.assert_array_equal(photo_core.load_rgb(export),applied)
    photo_core.save_project(project_path,app._project_data(project_path))
    app.undo()
    wait()
    assert app._plan(export=True).mask is None and app.apply_defects.instate(['!disabled'])
    app.load_project_file(str(project_path))
    wait()
    assert app._plan(export=True).mask is not None and app.apply_defects.instate(['disabled'])
    app.brightness_var.set(5)
    app._tone_changed()
    wait()
    assert app._plan(export=True).mask is app.auto_mask_full and app.auto_mask_full is not None
    app.brightness_var.set(0)
    app._tone_changed()
    wait()
    # Leave an approved cleanup on photo 2 and independent edits on photo 1.
    app.next_candidate()
    wait()
    assert app.candidate_index==0 and app.auto_mask_full is None
    app.tabs['ЧБ'].invoke()
    app.look_buttons['portrait'].invoke()
    app.brightness_var.set(6)
    app.light_vars['shadows'].set(14)
    app.strokes=[dict(kind='paint',points=[[.22,.34]],radius=.025)]
    app.ratio_var.set('1:1')
    app._geometry_changed()
    wait()
    first=np.rot90(app._plan(True).repaired(lambda _:None),app.rotate_count)
    both=Path(tmp)/'both.photorect.json'
    with patch.object(filedialog,'asksaveasfilename',return_value=str(both)):
        app.save_project_dialog()
        wait()
    app.load_project_file(str(both))
    wait()
    assert app.candidate_index==0 and app._mono_settings().mode=='portrait'
    assert app.light_vars['shadows'].get()==14 and app.strokes and app.ratio_var.get()=='1:1'
    app.next_candidate()
    wait()
    assert app.color_mode=='color' and app.brightness_var.get()==0
    assert not app.strokes and app.ratio_var.get()=='По контуру' and not app._light_data()
    assert app.approve_auto_var.get() and app.auto_mask_full.any()
    mask_before=app.auto_mask_full.copy()
    # Move the left edge after approving the mask. Check registration and undo.
    app._remember()
    app.quad[[0,3],0]+=24
    app._reframe()
    app._recompute_preview()
    wait()
    assert app.approve_auto_var.get() and app.auto_mask_full.any()
    assert abs(np.nonzero(mask_before)[1].mean()-np.nonzero(app.auto_mask_full)[1].mean()-24)<1
    app.undo()
    wait()
    np.testing.assert_array_equal(app.auto_mask_full,mask_before)
    app.next_candidate()
    wait()
    assert app.batch_button.winfo_ismapped()
    mixed=Path(tmp)/'mixed'
    mixed.mkdir()
    app.format_var.set(photo_core.FORMATS['png'][0])
    with patch.object(filedialog,'askdirectory',return_value=str(mixed)):
        app.batch_button.invoke()
        wait()
    results=sorted(mixed.glob('*.png'))
    assert len(results)==2
    np.testing.assert_array_equal(photo_core.load_rgb(results[0]),first)
    np.testing.assert_array_equal(photo_core.load_rgb(results[1]),applied)
    app.auto_detect()
    wait()
    assert app.color_mode=='portrait' and app.rotate_count==3
    app.next_candidate()
    wait()
    assert app.approve_auto_var.get()
    np.testing.assert_array_equal(app.auto_mask_full,mask_before)
    app.load_project_file(str(project_path))
    wait()
    original_mask=app.auto_mask_full
    original_frames=[f.corners.copy() for f in app._scan_frames()]
    app.rotate(1)
    wait()
    assert app.rotate_count==1 and app.auto_mask_full is original_mask
    assert app.candidate_index==1
    assert all(np.array_equal(x,y.corners) for x,y in zip(original_frames,app._scan_frames()))
    app.undo()
    wait()
    assert app.rotate_count==0
    app.reset_defects.invoke()
    wait()
    assert not app.auto_mask_enabled and app._plan(export=True).mask is None
    assert app.reset_defects.instate(['disabled'])
    print('GUI scan + cleanup approval OK')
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
    # Review folders share the single-scan editor, but never its approval state.
    import app_paths
    import folder_review as review
    queue_dir=Path(tmp)/'очередь'
    queue_dir.mkdir()
    for name in ('2.png','10.png'):
        photo_core.save_lossless(queue_dir/name,sheet)
    with patch.object(app_paths,'data_dir',return_value=Path(tmp)/'profile'):
        r=app.folder
        with patch.object(filedialog,'askdirectory',return_value=str(queue_dir)):
            app.folder_button.invoke()
            wait()
        assert r.active and r.strip.base.winfo_ismapped() and not app.batch_button.winfo_ismapped()
        assert r.scan.path.name=='2.png' and len(r.scan.states)==2
        assert r.strip.done.winfo_width()>=r.strip.done.winfo_reqwidth()-1
        app._remember()
        app.brightness_var.set(13)
        app._tone_changed()
        r.copy_tone()
        app.rotate(1)
        app.zoom_var.set('100%')
        app._draw_right()
        wait()
        r.enter(SimpleNamespace(widget=root))
        wait()
        assert r.frame==1 and r.scan.states[0]=='ready'
        assert app.detect_button.instate(['disabled'])
        r.paste_tone()
        assert app.brightness_var.get()==13
        app.undo()
        wait()
        assert app.brightness_var.get()==0 and r.frame==1
        app.rotate(-1)
        wait()
        r.select(0)
        wait()
        assert app.zoom_var.get()=='100%' and app.rotate_count==1
        app.undo()
        wait()
        r.select(1)
        wait()
        assert r.scan.states[0]=='work' and app.rotate_count==3
        r.select(0)
        wait()
        app.zoom_var.set('Вписать')
        r.mark('ready')
        wait()
        r.mark('skip')
        wait()
        assert r.index==1 and r.frame==0 and r.scans[0].states==['ready','skip']
        r.mark('ready')
        wait()
        assert r.frame==1
        app.brightness_var.set(7)
        app._tone_changed()
        wait()
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            root.update()
            time.sleep(.025)
            if not r.dirty and not r.pending and r.scan.states[1]=='work':
                break
        assert review.load_review(r.scan.path,r.stamp)[1]['brightness']==7
        r.open(queue_dir)
        wait()
        assert r.index==1 and r.frame==1 and app.brightness_var.get()==7
        assert r.scans[0].states==['ready','skip'] and r.scan.states==['ready','work']
        ready=Path(tmp)/'approved'
        ready.mkdir()
        app.format_var.set(photo_core.FORMATS['png'][0])
        with patch.object(filedialog,'askdirectory',return_value=str(ready)):
            r.strip.export.invoke()
            wait()
        assert {p.name for p in ready.iterdir()}=={'2_01.png','10_01.png'}
        assert photo_core.load_rgb(ready/'2_01.png').mean()>photo_core.load_rgb(ready/'10_01.png').mean()
        app.load_photo(queue_dir/'2.png')
        wait()
        assert not r.active and not r.strip.base.winfo_ismapped()
        assert app.batch_button.winfo_ismapped() and app.brightness_var.get()==0
        assert app.full_frame_button.instate(['!disabled'])
        print('Folder review, autosave, resume, approved export and single-scan return OK')
    # Test manual frame management and the grading page on a second scan.
    from tkinter import simpledialog
    app.tabs['Свет'].invoke()
    panel=app.grading
    panel.selector.set('Кривая и цвет')
    panel.switch()
    wait()
    assert panel.graph.winfo_ismapped()
    panel.press(SimpleNamespace(x=120,y=50))
    panel.release(None)
    app._remember()
    panel.sliders['ev'][0].set(5)
    panel.slide('ev')
    app._tone_changed()
    wait()
    with patch.object(simpledialog,'askstring',return_value='Архив'):
        panel.store()
    panel.slot('B')
    panel.reset(False)
    assert not app.grade
    panel.slot('A')
    assert app.grade['ev']==5 and len(app.grade['RGB'])==3
    panel.reset(False)
    panel.load()
    assert app.grade['ev']==5
    app.rotate(1)
    app.undo()
    app.redo()
    assert app.rotate_count==1
    app.add_frame()
    x0,y0,scale,*_=app.left_mapping
    for x,y in [(60,55),(325,55),(325,250),(60,250)]:
        app._corner_start(SimpleNamespace(x=round(x0+x*scale),y=round(y0+y*scale)))
    wait()
    assert len(app._scan_frames())==3 and app.candidate_index==2
    app.rotate(2)
    app._select_candidate(1)
    with patch.object(messagebox,'askyesno',return_value=True):
        app.remove_frame()
    wait()
    assert len(app._scan_frames())==2 and app.rotate_count==2
    app.undo()
    assert len(app._scan_frames())==3
    app.redo()
    assert len(app._scan_frames())==2
    app._select_candidate(0)
    assert app.rotate_count==1 and app.grade['ev']==5
    app.recovery.flush(lambda:None)
    wait()
    draft=next(p for p in recovery.list_drafts() if p[0]==queue_dir/'2.png')
    app.load_photo(queue_dir/'2.png')
    wait()
    assert not app.grade
    app.recovery.restore(*draft)
    wait()
    assert app.rotate_count==1 and app.grade['ev']==5
    with patch.object(app_paths,'data_dir',return_value=Path(tmp)/'profile'):
        r.open(queue_dir)
        wait()
        r.go(0,1)
        wait()
        app.edit_frames(np.float32([[55,42],[300,42],[300,200],[55,200]]))
        assert len(r.scan.states)==3 and r.scan.states[0]=='ready'
        r.select(1)
        app.edit_frames(None)
        wait()
        app.undo()
        assert len(r.scan.states)==3 and r.scan.states[0]=='ready'
        app.redo()
        assert len(r.scan.states)==2 and r.scan.states[0]=='ready'
        app.edit_frames(None)
        assert r.scan.states==['ready'] and not app._is_scan()
        app.undo()
        assert len(r.scan.states)==2 and r.scan.states[0]=='ready'
        r.strip.leave()
        wait()
    # Auto edits regular controls. Manual offsets survive strength changes,
    # previews and HSL remain scoped to a frame and round-trip through a project.
    app.load_photo(str(Path(tmp)/'photo.png'))
    wait()
    app.use_full_frame()
    app.tabs['Свет'].invoke()
    panel=app.grading
    panel.selector.set('Авто')
    panel.switch()
    c=panel.color
    wait()
    assert c.apply_button.winfo_ismapped()
    # "Before" shows the untouched rectified frame even with active tone edits.
    c.modes.set('Тёмный скан')
    c.apply_button.invoke()
    wait()
    assert app.grade['ripple']==82 and app.grade['auto']['mode']=='rescue'
    assert c.scales['ripple'].winfo_ismapped()
    app.view_buttons['before'].invoke()
    wait()
    assert app._is_before()
    np.testing.assert_array_equal(app._render_right_array(app.working_preview),app.corrected_preview)
    assert not np.array_equal(app.corrected_preview,app.working_preview)
    assert app._plan(True).tone[-1]['grade']['ripple']==82
    app.tabs['ЧБ'].invoke()
    app.look_buttons['film'].invoke()
    wait()
    assert app.show_repair_var.get()
    app.rotate(1)
    app.view_buttons['before'].invoke()
    wait()
    for scale in (1,2):
        app.zoom_var.set(f'{scale*100}%')
        app._draw_right()
        wait()
        assert app._is_before() and app.full_rect is not None
        _,_,_,x,y,_,_=app.right_mapping
        pixels=photo_core.rotate_result(app.full_rect,1)
        for i,j in [(3,5),(77,45)]:
            actual=root.tk.call(str(app.right_image),'get',i*scale,j*scale)
            np.testing.assert_array_equal(actual,pixels[y+j,x+i])
    app.view_buttons['after'].invoke()
    wait()
    assert app.full_repaired.ndim==2
    app.zoom_var.set('Вписать')
    app.brightness_var.set(15)
    app._tone_slider()
    app.view_buttons['before'].invoke()
    root.after(200,root.quit)
    root.mainloop()
    assert app._is_before()
    app.rotate(-1)
    app._apply_edits({})
    app._recompute_preview()
    app.tabs['Свет'].invoke()
    wait()
    print('Raw Before, edited After, pending slider, rotation, 100% and 200% OK')
    c.modes.current(4)
    c.apply_button.invoke()
    wait()
    assert app.color_mode=='scan' and app.working_preview.ndim==2
    app.undo()
    wait()
    assert app.color_mode=='color' and 'auto' not in app.grade
    c.modes.current(1)
    c.apply_button.invoke()
    wait()
    assert app.grade['auto']['mode']=='faded'
    def slide(key,value):
        panel.checkpoint()
        c.values[key].set(value)
        c.slide(key)
        app._tone_changed()
        wait()
    slide('ev',c.current()['ev']+2)
    slide('strength',0)
    assert c.current()['ev']==2
    slide('strength',65)
    panel.selector.set('HSL')
    panel.switch()
    c.select(2)
    slide(0,20)
    slide(1,-25)
    slide(2,15)
    assert app.grade['hsl'][2]==[20,-25,15]
    panel.slot('B')
    c.clear(True)
    assert 'hsl' not in app.grade
    panel.slot('A')
    assert app.grade['hsl'][2]==[20,-25,15]
    proj=Path(tmp)/'colour.photorect.json'
    photo_core.save_project(proj,app._project_data(proj))
    app.load_project_file(str(proj))
    wait()
    assert app.grade['auto']['strength']==65 and app.grade['hsl'][2]==[20,-25,15]
    app.zoom_var.set('100%')
    app.view_repair('after')
    wait()
    slide(2,28)
    assert not app.worker_busy
    area=np.s_[10:150,62:308]
    visible=app.preview.crop(area,True)
    np.testing.assert_array_equal(visible,app._plan(True).repaired(lambda _:None)[area])
    # A pending full-frame job must not publish a stale setting after a new edit.
    slide('ev',4)
    slide('ev',1)
    deadline=time.monotonic()+30
    while app.full_repaired is None:
        root.update()
        time.sleep(.01)
        assert time.monotonic()<deadline,app.status_var.get()
    np.testing.assert_array_equal(app.full_repaired,photo_core.adjust_photo(app.full_rect,*app._tone()))
    print('Auto, manual offsets, HSL, A/B, project, zoom and idle render OK')
    app.recovery.shutdown()
    print('Draft, undo/redo, manual frames, curves, variants and presets OK')
    root.destroy()
