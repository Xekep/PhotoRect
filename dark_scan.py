"""Recover a narrow tonal range without amplifying scanner grain at the same rate."""
import cv2
import numpy as np


def _gray(image):
    return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image


def _stretch(image,limit):
    # Use the same density statistics for all strips. Skip paper and stray bright dust.
    h,w=image.shape[:2]
    dy,dx=h//25,w//25
    inner=image[dy:h-dy,dx:w-dx]
    scale=min(1,720/max(inner.shape[:2]))
    size=tuple(max(1,round(v*scale)) for v in inner.shape[1::-1])
    luma=_gray(cv2.resize(inner,size,interpolation=cv2.INTER_AREA).astype(np.float32))/limit
    lo,hi=np.percentile(luma,[.7,99.2])
    if hi-lo<.025 or np.median(luma)>.55:return None
    # Soft knees retain differences in bright fabric and very deep shadows.
    gain=min(3.4,.72/(hi-lo))
    black=min(.13,lo*gain)
    white=black+gain*(hi-lo)
    if white>.94 or gain<1:return None
    x=np.linspace(0,1,65536)
    y=black+gain*(x-lo)
    if black>0:
        y[x<lo]=black*np.exp((x[x<lo]-lo)*gain/black)
    y[x>hi]=1-(1-white)*np.exp(-(x[x>hi]-hi)*gain/(1-white))
    y+=.17*y*(1-y)
    return y.astype(np.float32)


def _guided(lum,radius,sigma):
    # Local linear estimate with the luminance itself as the edge guide.
    size=(2*radius+1,)*2
    avg=cv2.blur(lum,size)
    var=np.maximum(cv2.blur(lum*lum,size)-avg*avg,0)
    flat=(sigma*sigma)/(var+sigma*sigma)
    return lum+cv2.blur(flat*avg,size)-lum*cv2.blur(flat,size)


def recover(image,lift,smooth):
    """Process native samples in overlapping strips, retaining bit depth and size."""
    if not (lift or smooth):return image
    limit=np.iinfo(image.dtype).max
    curve=_stretch(image,limit) if lift else None
    if curve is None and not smooth:return image
    h,w=image.shape[:2]
    radius=max(1,min(9,round(max(h,w)/700)))
    # Two box passes at each radius require a halo on both sides.
    margin=2*(radius+2)
    # Small fitted previews have already been area-averaged.
    amount=smooth*.01*min(1,max(h,w)/1900+.12)
    out=np.empty_like(image)
    for top in range(0,h,256):
        end=min(h,top+256)
        start=max(top-margin,0)
        keep=slice(top-start,end-start)
        block=image[start:end+margin].astype(np.float32)/limit
        lum=_gray(block)
        clean=lum
        if smooth:
            fine=_guided(lum,2,.026)
            coarse=_guided(fine,radius,.019)
            clean=lum+amount*(coarse-lum)
        corrected=clean[keep]
        if curve is not None:
            mapped=curve[np.rint(np.clip(corrected,0,1)*65535).astype(np.int32)]
            corrected=corrected+lift*.01*(mapped-corrected)
        if image.ndim==3:
            chroma=block-lum[...,None]
            if smooth:
                size=(2*radius+1,)*2
                mean=cv2.blur(chroma,size)
                # Avoid bleeding colour across edges between saturated objects.
                delta=mean-chroma
                energy=cv2.transform(delta*delta,np.ones((1,3),np.float32))
                weight=amount/(1+energy*220)
                chroma+=weight[...,None]*delta
            corrected=corrected[...,None]+chroma[keep]
        out[top:end]=np.rint(np.clip(corrected,0,1)*limit).astype(image.dtype)
    return out
