"""Mask generation, texture transfer and local AI restoration at scan resolution."""
import cv2
import numpy as np

import ai_pack


def transfer(src, dst, mask, radius, feather, heal):
    """Blend only inside the stroke. Use the surrounding pixels for tone matching."""
    edge = cv2.copyMakeBorder(mask,1,1,1,1,cv2.BORDER_CONSTANT)
    dist = cv2.distanceTransform(edge,cv2.DIST_L2,5)[1:-1,1:-1]
    alpha = np.minimum(1.,dist/max(1.,radius*feather))
    alpha = alpha*alpha*(3-2*alpha)
    clean = (mask==0).astype(np.float32)
    box = (4*radius+3,)*2
    if heal:
        weight = cv2.boxFilter(clean,-1,box)
    for k in range(1 if src.ndim==2 else src.shape[2]):
        target = dst if dst.ndim==2 else dst[:,:,k]
        source = src if src.ndim==2 else src[:,:,k]
        delta = source.astype(np.float32)-target
        if heal:
            bias = cv2.boxFilter(clean*delta,-1,box)
            delta -= bias/np.maximum(weight,1e-6)
        target[:] = np.rint(np.clip(target+alpha*delta,0,np.iinfo(dst.dtype).max))


def remove(image,mask,report):
    x,y,w,h = cv2.boundingRect(mask)
    if w*h==0:
        return image.copy()
    if np.all(mask):
        raise ValueError('Оставь вокруг выделения участок исходного снимка для заполнения.')
    # Include intact texture around the defect without sending the entire scan.
    patch = np.s_[max(0,y-128):y+h+128,max(0,x-128):x+w+128]
    result = image.copy()
    region, selection = image[patch], mask[patch]
    if max(w,h)>640 and cv2.countNonZero(selection)>.1*w*h:
        # A large solid selection can cover entire tiles. Give the network
        # context on all four sides in one pass and composite only the mask.
        ph,pw = region.shape[:2]
        scale = 896/max(pw,ph)
        size = (max(1,round(pw*scale)),max(1,round(ph*scale)))
        reduced = cv2.resize(region,size,interpolation=cv2.INTER_AREA)
        small = cv2.resize(selection,size,interpolation=cv2.INTER_AREA)
        predicted = ai_pack.infer('lama',reduced,report,small)
        repaired = cv2.resize(predicted,(pw,ph),interpolation=cv2.INTER_CUBIC)
    else:
        repaired = ai_pack.infer('lama',region,report,selection)
    cv2.copyTo(repaired,mask[patch],result[patch])
    return result


def mix_noise(image, clean, strength):
    # Never blend into the prediction. The next strength uses the same endpoints.
    if strength >= 100:return clean
    if strength <= 0:return image
    amount = strength/100
    return cv2.addWeighted(image,1-amount,clean,amount,0)


def denoise(image,strength,report):
    return mix_noise(image,ai_pack.infer('noise',image,report),strength)


def scan_detail(image, strength, report):
    """Estimate print detail at a fixed scale, then transfer luminance at native resolution."""
    if not strength:
        return image
    from dark_scan import _gray
    from light_tools import _blur
    from photo_core import fit_image

    small, _ = fit_image(image, 1856)
    limit = np.iinfo(image.dtype).max
    original = _gray(small.astype(np.float32)) / limit
    if np.ptp(original) < .005:
        return image
    report('Детали скана • SCUNet')
    clean = denoise(small, 100, report)
    y = _gray(clean.astype(np.float32)) / limit
    # Exclude isolated bright pinpoints from the contrast estimate.
    median = cv2.medianBlur(y, 3)
    a = cv2.GaussianBlur(median, (0, 0), .85)
    unit = min(y.shape) / 1300
    b = _blur(a, 3.5 * unit)
    c = _blur(a, 14 * unit)
    d = _blur(a, 62 * unit)
    # Bound each band separately so strong contours do not get a wide bright rim.
    delta = (.047 * np.tanh(22 * (a-b)) + .08 * np.tanh(9 * (b-c))
             + .11 * np.tanh(4 * (c-d)))
    delta += .095 * (.55 - _blur(a, 145 * unit)) + .16 * (a-.4) + .085 * (.96-a)**2
    delta *= np.minimum(1, (1-a)*4) * np.minimum(1, a*6)
    target = y + delta - .8 * np.maximum(0, y-median-.025)

    # Sample both maps at the same pixel centres across strip boundaries.
    h, w = image.shape[:2]
    sy, sx = y.shape[0]/h, y.shape[1]/w
    gradient = cv2.morphologyEx(median, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    flat = 1 / (1 + 120 * gradient**2)
    maps = cv2.merge((original, target, flat))
    out = np.empty_like(image)
    for top in range(0, h, 256):
        report(f'Детали скана • {top*100//h}%')
        src = image[top:top+256].astype(np.float32) / limit
        mat = np.float64([[sx, 0, (sx-1)/2], [0, sy, (top+.5)*sy-.5]])
        sample = cv2.warpAffine(maps, mat, (w, len(src)),
                                flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                borderMode=cv2.BORDER_REPLICATE)
        base, enhanced, smooth = cv2.split(sample)
        # Keep high-frequency edges, attenuate residual grain on smooth paper.
        residual = _gray(src) - base
        # Tiny, much brighter samples on dark paper usually come from dust.
        # Limit suppression to areas smooth at the scale of the print.
        speck = np.clip((residual-.08)*7, 0, 1) * smooth
        shift = enhanced - base - residual * np.maximum(.75/(1 + 120*residual**2), .84*speck)
        if src.ndim == 3:
            shift = np.clip(shift, -src.min(axis=2), 1-src.max(axis=2))[..., None]
        else:
            shift = np.clip(shift, -src, 1-src)
        out[top:top+256] = np.rint((src + (strength/100)*shift) * limit)
    return out


def dust_mask(gray,sensitivity,report):
    """Small isolated impulses only. Reject texture, connected edges and lettering."""
    h,w = gray.shape
    out = np.zeros_like(gray)
    threshold = round(70-sensitivity*.48)
    for y in range(0,h,1024):
        report(f'Поиск пыли • {y*100//h}%')
        for x in range(0,w,1024):
            top,left = max(0,y-48),max(0,x-48)
            tile = gray[top:y+1072,left:x+1072]
            background = cv2.medianBlur(tile,7)
            diff = cv2.absdiff(tile,background)
            # Suppress high-contrast surroundings even when the central dot is bright.
            kernel = np.ones((9,9),np.uint8)
            flat = cv2.morphologyEx(background,cv2.MORPH_GRADIENT,kernel)<threshold
            seeds = np.uint8((diff>threshold)&flat)*255
            _,labels,stats,_ = cv2.connectedComponentsWithStats(seeds)
            widths,heights,areas = stats[:,2:].T
            accept = (widths<=5)&(heights<=5)&(areas<=18)&(areas*2>=widths*heights)
            accept[0] = False
            selected = np.uint8(accept[labels])*255
            near = cv2.dilate(selected,np.ones((3,3),np.uint8))
            selected |= near & (np.uint8(diff>threshold*.38)*255)
            # Fibres and clumps may be much longer than 5px. Look for narrow
            # dark ridges, including weak fragments near other strong dirt.
            smooth = cv2.GaussianBlur(tile,(0,0),3.5)
            dark = cv2.subtract(smooth,tile)
            light = cv2.subtract(tile,smooth)
            low = max(7,round(threshold*.32))
            gradient = cv2.morphologyEx(smooth,cv2.MORPH_GRADIENT,kernel)
            peaks = (dark>low)|(light>low*1.35)
            isolated = (gradient<np.maximum(19,dark.astype(np.int16)*2)) & (smooth>65)
            strong = peaks & isolated
            density = cv2.boxFilter(strong.astype(np.uint8),cv2.CV_32S,(45,45),normalize=False)
            texture = cv2.boxFilter(gradient,-1,(29,29))
            soil = np.uint8((density>10)&(density<420)&(smooth>70)&(texture<22)&
                            (gradient<36)&(dark>max(5,low*.55)))*255
            candidate = soil | np.uint8(strong & (dark>low*1.25) & (texture<27))*255
            if candidate.any():
                _,regions,boxes,_=cv2.connectedComponentsWithStats(candidate)
                bw,bh,size=boxes[:,2:].T
                keep=(size>=3)&(size<750)&(bw<110)&(bh<110)
                keep[0]=False
                selected |= cv2.dilate(keep[regions].astype(np.uint8)*255,np.ones((3,3),np.uint8))
            # Wider isolated dirt can disappear in the 7px median background.
            # Test its surrounding ring to avoid filling ordinary shaded edges.
            wide=cv2.morphologyEx(tile,cv2.MORPH_BLACKHAT,
                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(23,23)))
            blobs=np.uint8(wide>threshold)*255
            for contour in cv2.findContours(blobs,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
                bx,by,bw,bh=cv2.boundingRect(contour)
                if min(bw,bh)<5 or max(bw,bh)>85 or cv2.contourArea(contour)<25:continue
                if min(bx,by)<4 or bx+bw+4>=tile.shape[1] or by+bh+4>=tile.shape[0]:continue
                ring=tile[by-4:by+bh+4,bx-4:bx+bw+4]
                border=np.concatenate((ring[0],ring[-1],ring[:,0],ring[:,-1]))
                if border.std()<threshold*.46 and border.mean()-ring.min()>threshold*1.4:
                    cv2.drawContours(selected,[contour],0,255,-1)
                    cv2.drawContours(selected,[contour],0,255,5)
            out[y:y+1024,x:x+1024] = selected[y-top:y-top+1024,x-left:x-left+1024]
    return out


def find_faces(image,report):
    path = ai_pack.directory()/'yunet.onnx'
    if not path.is_file():
        raise ValueError(ai_pack.INSTALL_NOTE)
    ai_pack.verify(path,ai_pack.MODELS[path.name][1])
    report('Поиск лиц • YuNet…')
    h,w = image.shape[:2]
    ratio = min(1,1400/max(h,w))
    size = (max(1,round(w*ratio)),max(1,round(h*ratio)))
    frame = cv2.resize(image,size,interpolation=cv2.INTER_AREA)
    if frame.dtype==np.uint16:
        frame = cv2.convertScaleAbs(frame,alpha=1/257)
    frame = cv2.cvtColor(frame,cv2.COLOR_GRAY2BGR if frame.ndim==2 else cv2.COLOR_RGB2BGR)
    detector = cv2.FaceDetectorYN.create(str(path),'',size,.65)
    _,faces = detector.detect(frame)
    if faces is None:
        return []
    return [face[:14]/ratio for face in faces]


def protect_faces(image,mask,report,features=False):
    faces = find_faces(image,report)
    for face in faces:
        x,y,fw,fh = face[:4]
        if features:
            eyes = face[4:8].reshape(2,2)
            mouth = face[10:14].reshape(2,2)
            angle = float(np.degrees(np.arctan2(*(eyes[1]-eyes[0])[::-1])))
            for eye in eyes:
                cv2.ellipse(mask,tuple(np.rint(eye).astype(int)),
                            (round(fw*.115),round(fh*.052)),angle,0,360,0,-1)
            cv2.ellipse(mask,tuple(np.rint(mouth.mean(axis=0)).astype(int)),
                        (round(fw*.22),round(fh*.075)),angle,0,360,0,-1)
            continue
        center = (round(x+fw/2),round(y+fh/2))
        cv2.ellipse(mask,center,(round(fw*.65),round(fh*.66)),0,0,360,0,-1)
    return len(faces)


def follow_creases(gray,seed,sensitivity):
    """Follow faint connected highlights past gaps in a neural scratch mask."""
    smoothed=cv2.GaussianBlur(gray,(3,3),.65)
    detail=cv2.morphologyEx(smoothed,cv2.MORPH_TOPHAT,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(13,13)))
    binary=np.uint8(detail>max(5,round(16-sensitivity*.15)))*255
    joined=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
    _,labels,stats,_=cv2.connectedComponentsWithStats(joined)
    bw,bh,area=stats[:,2:].T
    length=np.maximum(bw,bh)
    support=np.bincount(labels[seed!=0],minlength=len(area))
    keep=(length>=30)&(area<length*11)&(support>=np.maximum(6,area*.07))
    keep[0]=False
    traced=keep[labels].astype(np.uint8)*255
    # Bridge separated segments only when the intervening pixels also
    # contain a narrow highlight. Do not connect arbitrary mask endpoints.
    segments=cv2.HoughLinesP(seed,1,np.pi/360,threshold=42,minLineLength=65,maxLineGap=80)
    if segments is not None:
        near=cv2.dilate(binary,np.ones((5,5),np.uint8))
        for x1,y1,x2,y2 in segments[:1200,0]:
            count=int(np.hypot(x2-x1,y2-y1))+1
            xs=np.rint(np.linspace(x1,x2,count)).astype(int)
            ys=np.rint(np.linspace(y1,y2,count)).astype(int)
            gap=seed[ys,xs]==0
            if gap.sum()<4 or gap.mean()>.7:continue
            if (near[ys[gap],xs[gap]]!=0).mean()>.72:
                cv2.line(traced,(x1,y1),(x2,y2),255,2)
    return traced


def propose(image,sensitivity,lines,dust,neural,protect,report):
    from photo_core import suggest_scratch_mask
    if not lines and not dust:
        raise ValueError('Выбери поиск царапин или пыли.')
    gray = cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image
    if gray.dtype==np.uint16:
        gray = cv2.convertScaleAbs(gray,alpha=1/257)
    h,w = gray.shape
    if lines and neural:
        scale = min(1,2560/max(h,w))
        small = cv2.resize(gray,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        prob = ai_pack.infer('scratch',small,report)
        limit = round(220-1.8*sensitivity)
        mask = prob.copy()
        cv2.threshold(mask,limit,255,cv2.THRESH_BINARY,dst=mask)
        # Bridge short gaps in long creases, then cover both the highlight
        # and the shadow on the sides of the fold at native resolution.
        _,labels,stats,_=cv2.connectedComponentsWithStats(mask)
        bw,bh,area=stats[:,2:].T
        # Only extend long thin detections. Joining unrelated dust specks
        # can otherwise turn a patterned garment into one solid mask.
        length=np.maximum(bw,bh)
        long=(length>=44)&(area<length*10)
        long[0]=False
        ridges=long[labels].astype(np.uint8)*255
        ridges |= follow_creases(small,mask,sensitivity)
        joined=ridges.copy()
        for angle in range(0,180,15):
            dx,dy=np.rint(9*np.array([np.cos(np.radians(angle)),np.sin(np.radians(angle))])).astype(int)
            kernel=np.zeros((19,19),np.uint8)
            cv2.line(kernel,(9-dx,9-dy),(9+dx,9+dy),1)
            joined |= cv2.morphologyEx(ridges,cv2.MORPH_CLOSE,kernel,borderValue=0)
        radius=max(1,round((3+sensitivity*.14)*scale))
        support=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*radius+1,)*2)
        mask=cv2.dilate(mask,np.ones((3,3),np.uint8)) | cv2.dilate(joined,support)
        mask=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
    elif lines:
        report('Поиск царапин в полном разрешении…')
        mask = suggest_scratch_mask(gray,sensitivity)
    else:
        mask = np.zeros_like(gray)
    if dust:
        mask |= dust_mask(gray,sensitivity,report)
    count = None
    if protect=='features':
        count = protect_faces(image,mask,report,features=True)
    elif protect:
        count = protect_faces(image,mask,report)
    return mask,count


def colorize(image,report):
    # Only take chroma from the network. Keep full-resolution lightness.
    from photo_core import fit_image
    gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY) if image.ndim==3 else image
    small=fit_image(gray,1024)[0]
    colored=ai_pack.infer('ddcolor',small,report)
    limit=np.iinfo(image.dtype).max
    lab=cv2.cvtColor(colored.astype(np.float32)/limit,cv2.COLOR_RGB2Lab)
    h,w=gray.shape
    out=np.empty((h,w,3),image.dtype)
    for y in range(0,h,128):
        block=gray[y:y+128].astype(np.float32)/limit
        yy,xx=np.mgrid[y:y+len(block),:w].astype(np.float32)
        channels=cv2.remap(lab,(xx+.5)*lab.shape[1]/w-.5,(yy+.5)*lab.shape[0]/h-.5,
                           cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        channels[:,:,0]=cv2.cvtColor(cv2.cvtColor(block,cv2.COLOR_GRAY2RGB),cv2.COLOR_RGB2Lab)[:,:,0]
        out[y:y+128]=np.rint(cv2.cvtColor(channels,cv2.COLOR_Lab2RGB)*limit)
    return out


def face_levels(faces, shape, settings):
    # Match saved normalized positions after a full-resolution re-detection.
    # A missing or ambiguous match must never transfer a correction to a bystander.
    if not isinstance(settings,list):
        return [int(settings)]*len(faces)
    h,w=shape[:2]
    levels=[0]*len(faces)
    for u,v,amount in settings:
        matches=[i for i,(x,y,fw,fh,*_) in enumerate(faces)
                 if abs(x+fw*.5-u*w)<fw*.4 and abs(y+fh*.5-v*h)<fh*.4]
        if len(matches)==1:
            levels[matches[0]]=int(amount)
    return levels


def restore_faces(image,strength,report):
    from photo_core import display_rgb
    # FFHQ reference landmarks for aligned 512px GFPGAN crops.
    reference=np.float32([[192.98,239.95],[318.90,240.19],[256.63,314.02],
                          [201.26,371.41],[313.09,371.15]])
    patches=[]
    transforms=[]
    faces=find_faces(image,report)
    for face,amount in zip(faces,face_levels(faces,image.shape,strength)):
        if not amount:continue
        matrix,_=cv2.estimateAffinePartial2D(face[4:].reshape(5,2),reference,method=cv2.LMEDS)
        if matrix is None:continue
        patch=cv2.warpAffine(image,matrix,(512,512),borderMode=cv2.BORDER_REFLECT)
        patches.append(display_rgb(patch))
        transforms.append((matrix,amount))
    if not patches:
        raise ValueError('Лиц не найдено. Отключи восстановление лиц или уточни рамку.')
    restored=ai_pack.infer('gfpgan',np.stack(patches),report)
    h,w=image.shape[:2]
    out=image.copy()
    matte=np.zeros((512,512),np.float32)
    cv2.ellipse(matte,(256,282),(155,190),0,0,360,1,-1)
    matte=cv2.GaussianBlur(matte,(0,0),20)
    for patch,(matrix,amount) in zip(restored,transforms):
        inv=cv2.invertAffineTransform(matrix)
        corners=cv2.transform(np.float32([[[0,0],[512,0],[512,512],[0,512]]]),inv)[0]
        left,top=np.maximum(0,np.floor(corners.min(axis=0)).astype(int))
        right,bottom=np.minimum([w,h],np.ceil(corners.max(axis=0)).astype(int))
        if right<=left or bottom<=top:continue
        inv[:,2]-=[left,top]
        size=(right-left,bottom-top)
        alpha=cv2.warpAffine(matte,inv,size)*np.clip(amount/100,0,1)
        new=cv2.warpAffine(patch,inv,size)
        if image.ndim==2:new=cv2.cvtColor(new,cv2.COLOR_RGB2GRAY)
        else:alpha=alpha[:,:,None]
        if image.dtype==np.uint16:new=new.astype(np.uint16)*257
        dst=out[top:bottom,left:right]
        dst[:]=np.rint(dst*(1-alpha)+new*alpha)
    return out


def finish_image(image,faces,color,upscale,scan_strength,report):
    from photo_core import check_size
    if upscale:check_size(image.shape[1]*2,image.shape[0]*2)
    if scan_strength:image=scan_detail(image,scan_strength,report)
    if faces:image=restore_faces(image,faces,report)
    if color:image=colorize(image,report)
    if upscale:image=ai_pack.infer('realesrgan',image,report)
    return image
