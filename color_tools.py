"""Automatic adjustments for scanned prints and an eight-band HSL mixer."""
import cv2
import numpy as np

from monochrome import BANDS, COLOR_MODES

MODES = {'natural':'Естественный', 'faded':'Выцветшее фото', 'cast':'Цветовой налёт',
         'dark':'Недоэкспонированное', 'archive':'ЧБ-архив', 'rescue':'Тёмный скан'}
COLOR = ('saturation','vibrance','hsl')
RANGES = {'ev':(-30,30,0), 'contrast':(60,150,100), 'shadows':(-100,100,0),
          'highlights':(-100,100,0), 'black':(0,125,0), 'white':(130,255,255),
          'warmth':(-150,150,0), 'tint':(-150,150,0),
          'saturation':(-100,100,0), 'vibrance':(-100,100,0), 'ripple':(0,100,0)}
DEFAULT = {k:r[2] for k,r in RANGES.items()}


def validate(data):
    for k in ('saturation','vibrance'):
        if type(data.get(k,0)) is not int or abs(data.get(k,0))>100:
            raise ValueError('Недопустимая насыщенность.')
    if type(data.get('ripple',0)) is not int or not 0<=data.get('ripple',0)<=100:
        raise ValueError('Недопустимая сила подавления ряби.')
    if 'hsl' in data:
        rows=data['hsl']
        if (not isinstance(rows,list) or len(rows)!=len(BANDS) or
                any(not isinstance(r,list) or len(r)!=3 or
                    any(type(x) is not int or abs(x)>100 for x in r) for r in rows)):
            raise ValueError('Неверный цветовой микшер HSL.')
    if 'auto' not in data:return
    a=data['auto']
    def valid(values):
        # 3.2.0 auto presets predate the ripple control.
        return (isinstance(values,dict) and values.keys() in (RANGES.keys(), RANGES.keys()-{'ripple'})
                and all(type(v) is int and RANGES[k][0]<=v<=RANGES[k][1] for k,v in values.items()))
    if (not isinstance(a,dict) or a.get('mode') not in tuple(MODES)
            or type(a.get('strength')) is not int or not 0<=a['strength']<=100
            or a.get('original') not in tuple(COLOR_MODES)
            or not valid(a.get('base')) or not valid(a.get('goal'))):
        raise ValueError('Неверная автокоррекция.')


def bounded(key,value):
    lo,hi,_=RANGES[key]
    return max(lo,min(hi,round(float(value))))


def blend(auto,strength,values):
    # Preserve edits made by hand after Auto, including when sliding back to zero.
    out={}
    for k,default in DEFAULT.items():
        base=auto['base'].get(k,default)
        d=(auto['goal'].get(k,default)-base)/100
        offset=values[k]-round(base+d*auto['strength'])
        out[k]=bounded(k,round(base+d*strength)+offset)
    return out


def suggest(image,mode):
    """Estimate editable controls from the interior, with restrained white balance."""
    if mode not in MODES:raise ValueError('Неизвестный режим коррекции.')
    from grading import neutral
    h,w=image.shape[:2]
    dy,dx=h//24,w//24
    sample=image[dy:h-dy,dx:w-dx]
    scale=min(1,640/max(sample.shape[:2]))
    if scale<1:sample=cv2.resize(sample,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
    rgb=sample.ndim==3
    a=sample.astype(np.float32)/np.iinfo(image.dtype).max
    lum=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY) if rgb else a
    lo,p10,mid,p90,hi=np.percentile(lum,[.5,10,50,90,99.5])
    result=DEFAULT.copy()
    if mode=='rescue':
        result['ripple']=82
        return result
    dark=mode=='dark'
    faded=mode=='faded'
    mono=mode=='archive' or not rgb
    if hi-lo>.025:
        # Limit positive exposure by useful highlight headroom. Open deep shadows
        # separately so that white shirts and skies retain texture.
        ev=np.log2((.49 if dark else .45)/max(.035,mid))*1.55
        if ev>0:ev=min(ev,max(.0,2*np.log2(.985/max(.05,hi))))
        ev=float(np.clip(ev,-.85,1.65 if dark else 1.05))
        result['ev']=round(10*ev)
        gain=2**(result['ev']/21)
        stretch=.86 if faded or mono else .52
        result['black']=min(88,round(max(0,lo*gain-.025)*255*stretch))
        result['white']=max(153,255-round(max(0,.97-hi*gain)*255*stretch))
        result['shadows']=round(np.clip((.33-p10*gain)*95+(25 if dark else 0),0,74))
        result['highlights']=-round(np.clip((p90*gain-.78)*132,0,43))
        result['contrast']=100+round(np.clip((.77-(hi-lo)*gain)*(16 if faded else 10),-4,10))
    if not mono:
        chroma=np.ptp(a,axis=2)
        usable=(lum>.09)&(lum<.95)&(a.max(axis=2)<.99)
        if usable.any():
            cutoff=min(.40 if mode=='cast' else .20,np.percentile(chroma[usable],30))
            sel=usable&(chroma<=cutoff)
            if sel.sum()>=max(8,lum.size//100):
                try:balance=neutral(sample[sel].reshape(-1,1,3))
                except ValueError:balance={}
                weight=.92 if mode=='cast' else (.62 if faded else .42)
                for key,v in balance.items():result[key]=round(np.clip(v*weight,-65,65))
            c=float(np.median(chroma[usable]))
            if c>.015:
                result['vibrance']=round(np.clip((.26-c)*(150 if faded else 85),0,35))
                result['saturation']=round(np.clip((.20-c)*(55 if faded else 18),-8,10))
    return result


def _mixer(rows):
    # Wrap around red. Smoothstep gives adjacent bands a continuous transition.
    centers=np.array([b[1] for b in BANDS]+[360])
    hue=np.arange(3600)/10
    i=np.searchsorted(centers,hue,side='right')-1
    t=((hue-centers[i])/(centers[i+1]-centers[i]))[:,None]
    t=t*t*(3-2*t)
    values=np.array(rows+[rows[0]],np.float32)/100
    return (values[i]+(values[i+1]-values[i])*t).astype(np.float32)


def mix(image,settings):
    sat=settings.get('saturation',0)/100
    vib=settings.get('vibrance',0)/100
    rows=settings.get('hsl')
    if image.ndim!=3 or not (sat or vib or rows):return image
    lut=_mixer(rows) if rows else None
    limit=np.iinfo(image.dtype).max
    out=np.empty_like(image)
    for y in range(0,len(image),128):
        tile=image[y:y+128]
        hls=cv2.cvtColor(tile.astype(np.float32)/limit,cv2.COLOR_RGB2HLS)
        h,l,s=cv2.split(hls)
        if lut is not None:
            dh,ds,dl=cv2.split(lut[np.rint(h*10).astype(np.int32)%3600])
            h=(h+dh*45)%360
            l+=dl*np.minimum(l,1-l)*np.minimum(s*5,1)
            s*=1+ds
        s=np.clip(s*(1+sat)*(1+vib*(1-np.clip(s,0,1))),0,1)
        rgb=cv2.cvtColor(cv2.merge((h,l,s)),cv2.COLOR_HLS2RGB)
        out[y:y+128]=np.rint(np.clip(rgb,0,1)*limit).astype(image.dtype)
    return out
