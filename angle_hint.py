"""Small non-interactive canvas labels for the geometry of the original image."""
import math
import numpy as np


def angle_degrees(before, point, after):
    a,b = np.asarray([before,after],np.float64)-point
    if min(a@a,b@b)<1e-8:
        return None
    return math.degrees(math.atan2(abs(a[0]*b[1]-a[1]*b[0]),a@b))


def loupe_position(width, height, points, active):
    """Choose the emptiest canvas corner, usually opposite the dragged vertex."""
    right,bottom = max(8,width-171),max(8,height-171)
    choices = [(right,8),(8,8),(right,bottom),(8,bottom)]
    choices.extend([(width//2-80,8),(width//2-80,bottom),(right,height//2-80),(8,height//2-80)])
    relevant = [active,(active-1)%4,(active+1)%4]
    def score(pos):
        gaps = np.max(np.abs(points-(np.array(pos)+80)),axis=1)
        return (gaps[active]>=100, int(np.sum(gaps[relevant]>=100)),
                int(np.sum(gaps>=100)),float(gaps[relevant].min()))
    return max(choices,key=score)


def _position(x,y,w,h,cw,ch,occupied):
    # Try just outside the frame first. A second row keeps the labels
    # separate on a sheet where several small prints share the canvas.
    above,below = y-h-20,y+20
    if y>=ch/2:
        above,below = below,above
    choices = [(x-w/2,above),(x-w/2,below),(x+21,y-h/2),(x-w-21,y-h/2)]
    for top in (above,below,y-26-2*h,y+26+h):
        choices.extend((left,top) for left in (x-w/2,x-w,x))
    def clear(left,top):
        return all(left+w+4<x0 or left>x1+4 or top+h+4<y0 or top>y1+4
                   for x0,y0,x1,y1 in occupied)
    for left,top in choices:
        left = max(3,min(left,cw-w-3))
        top = max(3,min(top,ch-h-3))
        if clear(left,top):
            return left,top
    # With very small frames the nearby area may be fully occupied.
    columns = sorted(range(3,max(4,cw-w-2),8),key=lambda l:abs(l+w/2-x))
    for top in sorted(range(3,max(4,ch-h-2),6),key=lambda t:abs(t+h/2-y)):
        for left in columns:
            if clear(left,top):
                return left,top
    return 3,3


def draw_angle(canvas, palette, corners, positions, pointer, index=None, radius=16, *, neighbors=False):
    """Use native pixels for the angle and canvas coordinates for hit-testing."""
    canvas.delete('angle')
    positions = np.asarray(positions)
    if index is None:
        distances = np.linalg.norm(positions-pointer,axis=1)
        index = int(distances.argmin())
        if distances[index]>radius:
            return
    indices = [index]
    if neighbors:
        indices.extend(((index-1)%4,(index+1)%4))
    occupied = [(x-9,y-9,x+9,y+9) for x,y in positions]
    loupe = canvas.bbox('magnification')
    if loupe:
        occupied.append(loupe)
    cw,ch = canvas.winfo_width(),canvas.winfo_height()
    for i in indices:
        angle = angle_degrees(corners[i-1],corners[i],corners[(i+1)%len(corners)])
        if angle is None:
            continue
        angle = round(angle,1)
        delta = angle-90
        label = f'{angle:.1f}°'
        if neighbors:
            label = f'№{i+1}  {label}'
        if i==index:
            label += f'  ({delta:+.1f}°)' if delta else '  ·  прямой'
        tags = ('angle','loupe',f'angle-{i}')
        item = canvas.create_text(0,0,anchor='nw',font=('Segoe UI',-13,'bold'),
                                  text=label.replace('.',','),fill=palette.on_inverse,tags=tags)
        x1,y1,x2,y2 = canvas.bbox(item)
        w,h = x2-x1+18,y2-y1+10
        left,top = _position(*positions[i],w,h,cw,ch,occupied)
        canvas.create_rectangle(left,top,left+w,top+h,fill=palette.inverse,
                                outline=palette.blue if i==index else palette.border,tags=tags)
        canvas.move(item,left+9-x1,top+5-y1)
        canvas.tag_raise(item)
        occupied.append(canvas.bbox(f'angle-{i}'))
