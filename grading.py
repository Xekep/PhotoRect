"""Tone curves and white balance at native scan precision."""
import numpy as np

RANGES = {'ev':(-30,30,0),'black':(0,125,0),'white':(130,255,255),
          'warmth':(-150,150,0),'tint':(-150,150,0)}
CHANNELS = ('RGB','R','G','B')
IDENTITY = [[0,0],[255,255]]


def validate(data):
    if not isinstance(data,dict):
        raise ValueError('Некорректные параметры цвета.')
    import color_tools
    color_tools.validate(data)
    for name,(lo,hi,default) in RANGES.items():
        n = data.get(name,default)
        if type(n) is not int or not lo <= n <= hi:
            raise ValueError('Недопустимое значение коррекции цвета.')
    for key in CHANNELS:
        points = data.get(key,IDENTITY)
        if (not isinstance(points,list) or not 2 <= len(points) <= 32 or
            any(not isinstance(pair,list) or len(pair)!=2 or
                any(type(v) is not int or v<0 or v>255 for v in pair) for pair in points)
            or points[0][0]!=0 or points[-1][0]!=255 or
                any(a[0]>=b[0] for a,b in zip(points,points[1:]))):
            raise ValueError('Неверная тоновая кривая.')


def _linear(v):
    return np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)


def neutral(sample):
    if sample.ndim!=3:
        raise ValueError('Для баланса белого нужен цветной скан.')
    rgb = np.median(sample.reshape(-1,3),axis=0)/np.iinfo(sample.dtype).max
    if rgb.min()<.02 or rgb.max()>.995:
        raise ValueError('Выбери более ровный серый участок без пересвета.')
    r,g,b = np.log2(_linear(rgb))
    return dict(warmth=int(np.clip(round((b-r)*50),-150,150)),
                tint=int(np.clip(round((g-(r+b)/2)*100),-150,150)))


def apply(image, data):
    if not data:
        return image
    validate(data)
    mono = image.ndim == 2
    limit = np.iinfo(image.dtype).max
    base = np.linspace(0.,1.,limit+1)
    ev = data.get('ev',0)/10
    w,t = data.get('warmth',0)/100,data.get('tint',0)/100
    gains = [0.] if mono else [w+t/3,-2*t/3,-w+t/3]
    low,high = data.get('black',0),data.get('white',255)
    tables = []
    for offset,channel in zip(gains,CHANNELS[1:]):
        y = base
        if ev+offset:
            lin = _linear(base) * 2**(ev+offset)
            y = np.where(lin<=.0031308,12.92*lin,1.055*lin**(1/2.4)-.055)
        y = (y*255-low)/(high-low)
        for key in (('RGB',) if mono else ('RGB',channel)):
            if key in data:
                xs,ys = np.asarray(data[key]).T/255
                y = np.interp(y,xs,ys)
        tables.append(np.rint(np.clip(y,0,1)*limit).astype(image.dtype))
    out = np.empty_like(image)
    for y in range(0,len(image),128):
        tile = image[y:y+128]
        if mono:
            out[y:y+128] = tables[0][tile]
        else:
            for i,lut in enumerate(tables):
                out[y:y+128,:,i] = lut[tile[:,:,i]]
    return out


def clipping(rgb):
    out = rgb.copy()
    out[rgb.max(axis=2)==0] = (42,110,255)
    out[rgb.min(axis=2)==255] = (255,55,48)
    return out
