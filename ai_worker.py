"""Runs only in the optional PyTorch environment. Input and output are local arrays."""
from pathlib import Path
import sys
import json
import gc

import numpy as np
import torch
import torch.nn.functional as F


def scratch_detector(device):
    # Microsoft BOPBTL inference from the checkpoint tensors, no training dependencies.
    weights = torch.load('scratch.pt', map_location='cpu', weights_only=True)['model_state']
    w = {k: v.to(device) for k,v in weights.items()}

    def conv(x, key, pad=1):
        return F.conv2d(F.pad(x, (pad,)*4, 'reflect'), w[key+'.weight'], w[key+'.bias'])

    def block(x, key, count=2):
        for i in range(count):
            x = conv(x, key+str(4*i+1))
            bn = key+str(4*i+2)+'.'
            x = F.batch_norm(x, w[bn+'running_mean'], w[bn+'running_var'], w[bn+'weight'], w[bn+'bias'])
            x = F.leaky_relu(x, 0.2)
        return x

    def predict(x):
        x = F.leaky_relu(conv(x*2-1, 'first.1', 3), 0.2)
        skips = []
        for i in range(4):
            skips.append(x)
            key = f'down_sample.{i}.'
            x = block(x,key,1)
            x = F.conv2d(F.pad(x,(1,)*4,'reflect'), w[key+'4.filt'], stride=2, groups=x.size(1))
            x = block(x,f'down_path.{i}.block.')
        for i,skip in enumerate(reversed(skips)):
            x = F.interpolate(x,scale_factor=2,mode='bilinear',align_corners=False)
            x = conv(x,f'up_path.{i}.up.2')
            x = block(torch.cat((x,skip),1), f'up_path.{i}.conv_block.block.')
        return conv(x,'last.1').sigmoid()
    return predict


def denoiser(device):
    # SCUNet color_real_psnr. Each stage combines a residual convolution branch
    # and a transformer operating on alternating regular and shifted 8x8 windows.
    w = torch.load('scunet.pth', map_location=device, weights_only=True)
    coords = torch.arange(64, device=device)
    grid = torch.stack([coords//8, coords%8])
    dy,dx = grid[:,:,None]-grid[:,None,:]+7

    def conv(x, key, stride=1):
        return F.conv2d(x,w[key+'.weight'],w.get(key+'.bias'),stride,
                        padding=w[key+'.weight'].size(-1)//2 if stride==1 else 0)

    def attention(x, key, shifted):
        b,h,width,c = x.shape
        rows,cols = h//8,width//8
        if shifted:
            x = x.roll((-4,-4),(1,2))
        windows = x.reshape(b,rows,8,cols,8,c).transpose(2,3).reshape(-1,64,c)
        qkv = F.linear(windows,w[key+'embedding_layer.weight'],w[key+'embedding_layer.bias'])
        q,k,v = qkv.reshape(-1,64,3,c//32,32).permute(2,0,3,1,4)
        logits = (q@k.transpose(-2,-1))*(32**-.5)
        logits += w[key+'relative_position_params'][:,dy,dx]
        if shifted:
            # Exclude wrapped pixels at the two outer edges.
            split_y,split_x = (grid[:,:,None]<4)!=(grid[:,None,:]<4)
            view = logits.view(b,rows,cols,c//32,64,64)
            view[:,-1].masked_fill_(split_y,-torch.inf)
            view[:,:,-1].masked_fill_(split_x,-torch.inf)
        result = (logits.softmax(-1)@v).transpose(1,2).reshape(-1,64,c)
        result = F.linear(result,w[key+'linear.weight'],w[key+'linear.bias'])
        result = result.reshape(b,rows,cols,8,8,c).transpose(2,3).reshape(b,h,width,c)
        return result.roll((4,4),(1,2)) if shifted else result

    def stage(x, name, first=0):
        for j in range(4):
            key = f'{name}.{j+first}.'
            a,b = conv(x,key+'conv1_1').chunk(2,1)
            a = a+conv(F.relu(conv(a,key+'conv_block.0')),key+'conv_block.2')
            b = b.permute(0,2,3,1)
            t = key+'trans_block.'
            norm = F.layer_norm(b,(b.size(-1),),w[t+'ln1.weight'],w[t+'ln1.bias'])
            b = b+attention(norm,t+'msa.',j%2)
            norm = F.layer_norm(b,(b.size(-1),),w[t+'ln2.weight'],w[t+'ln2.bias'])
            mlp = F.gelu(F.linear(norm,w[t+'mlp.0.weight'],w[t+'mlp.0.bias']))
            b = b+F.linear(mlp,w[t+'mlp.2.weight'],w[t+'mlp.2.bias'])
            x = x+conv(torch.cat((a,b.permute(0,3,1,2)),1),key+'conv1_2')
        return x

    def predict(x):
        x = conv(x,'m_head.0')
        skips = []
        for i in (1,2,3):
            skips.append(x)
            name = f'm_down{i}'
            x = conv(stage(x,name),name+'.4',2)
        x = stage(x,'m_body')+x
        for i in (3,2,1):
            name = f'm_up{i}'
            x = F.conv_transpose2d(x,w[name+'.0.weight'],stride=2)
            x = stage(x,name,1)+skips.pop()
        return conv(x,'m_tail.0')
    return predict


def tiles(shape, mask, step, margin):
    h,w = shape
    for y in range(0,h,step):
        for x in range(0,w,step):
            end_y,end_x = min(h,y+step),min(w,x+step)
            core = np.s_[y:end_y,x:end_x]
            if mask is not None and not mask[core].any():
                continue
            top,left = max(0,y-margin),max(0,x-margin)
            region = np.s_[top:end_y+margin,left:end_x+margin]
            center = np.s_[y-top:end_y-top,x-left:end_x-left]
            yield core,region,center


_model = None
_registered = False


def release():
    global _model
    _model = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def model(mode,device):
    # Keep only one model alive. Never retain tensors belonging to a photo.
    global _model
    if _model is not None:
        if _model[:2] == (mode,device):
            return _model[2]
        release()
    if mode=='lama':
        net=torch.jit.load('big-lama.pt',map_location=device).eval()
    elif mode=='noise':
        net=denoiser(device)
    elif mode=='scratch':
        net=scratch_detector(device)
    else:
        net=extra(mode,device)
    _model=(mode,device,net)
    return net


def extra(mode,device):
    global _registered
    directory=str(Path('extras-1').resolve())
    if directory not in sys.path:sys.path.insert(0,directory)
    from spandrel import ModelLoader
    if mode=='ddcolor' and not _registered:
        import spandrel_extra_arches
        spandrel_extra_arches.install()
        _registered=True
    return ModelLoader().load_from_file(mode+'.pth').eval().to(device)


def enhance(mode,folder,device):
    print('>'+mode+' / '+device)
    net=model(mode,device)
    src=np.load(folder/'input.npy',mmap_mode='r')
    maximum=np.iinfo(src.dtype).max

    def tensor(tile):
        t=torch.from_numpy(tile.astype(np.float32)).to(device)/maximum
        return t[None,None] if t.ndim==2 else t.permute(2,0,1)[None]

    def pixels(t):
        if not torch.isfinite(t).all():raise ValueError('Invalid model output')
        return t[0].permute(1,2,0).clamp(0,1).mul(maximum).round().cpu().numpy().astype(src.dtype)

    if mode=='ddcolor':
        np.save(folder/'output.npy',pixels(net(tensor(src))))
    elif mode=='gfpgan':
        out=np.empty_like(src)
        for i,face in enumerate(src):
            print(f'>GFPGAN / {i+1} of {len(src)}')
            restored=net.model(tensor(face)*2-1,randomize_noise=False,return_rgb=False)[0]
            out[i]=pixels((restored+1)/2)
        np.save(folder/'output.npy',out)
    else:
        h,w=src.shape[:2]
        out=np.lib.format.open_memmap(folder/'output.npy',mode='w+',dtype=src.dtype,
                                      shape=(h*2,w*2)+src.shape[2:])
        parts=list(tiles((h,w),None,256,32))
        def twice(slices):
            return tuple(slice(2*s.start,2*s.stop) for s in slices)
        for i,(core,region,center) in enumerate(parts,1):
            print(f'>Real-ESRGAN / {i} of {len(parts)}')
            x=tensor(src[region])
            if x.size(1)==1:x=x.expand(-1,3,-1,-1)
            y=net(x)
            if src.ndim==2:
                y=y[:,0:1]*.299+y[:,1:2]*.587+y[:,2:3]*.114
            result=pixels(y)[twice(center)]
            out[twice(core)]=result[:,:,0] if src.ndim==2 else result
        out.flush()


@torch.inference_mode()
def process(mode, folder, device):
    name = torch.cuda.get_device_name() if device=='cuda' else 'CPU'
    print('>PhotoRect AI / '+name)
    if mode=='check':
        torch.ones(1,device=device).cpu()
        return
    if mode in ('ddcolor','gfpgan','realesrgan'):
        return enhance(mode,folder,device)
    src = np.load(folder/'input.npy',mmap_mode='r')
    out = np.lib.format.open_memmap(folder/'output.npy',mode='w+',dtype=src.dtype,shape=src.shape)
    mask = None
    net = model(mode,device)
    if mode=='lama':
        mask = np.load(folder/'mask.npy',mmap_mode='r')
        out[:] = src
        step,margin = 640,128
    elif mode=='noise':
        step,margin = 384,64
    else:
        step,margin = 512,64
    if mask is not None and max(src.shape[:2])<=step+2*margin:
        step = max(src.shape[:2])
    parts = list(tiles(src.shape[:2],mask,step,margin))
    maximum = np.iinfo(src.dtype).max
    for i,(core,region,center) in enumerate(parts,1):
        print(f'>{mode} / {name} / {i} of {len(parts)}')
        tile = src[region]
        h,w = tile.shape[:2]
        x = torch.from_numpy(tile.astype(np.float32)).to(device)/maximum
        x = x[None,None] if x.ndim==2 else x.permute(2,0,1)[None]
        if mode!='scratch' and x.size(1)==1:
            x = x.expand(-1,3,-1,-1)
        pad = (0,(-w)%64,0,(-h)%64)
        x = F.pad(x,pad,'replicate')
        if mask is not None:
            m = torch.from_numpy(mask[region].astype(np.float32)).to(device)[None,None]
            # Variable crops make TorchScript's second-call graph specialization
            # much slower than the inference itself.
            with torch.jit.optimized_execution(False):
                y = net(x,F.pad((m>0).float(),pad,'replicate'))
        else:
            y = net(x)
        if src.ndim==2 and y.size(1)==3:
            y = y[:,0:1]*.299+y[:,1:2]*.587+y[:,2:3]*.114
        y = y[0,:,:h,:w].permute(1,2,0)
        if src.ndim==2:
            y = y[:,:,0]
        pixels = y[center].clamp(0,1).mul(maximum).round().cpu().numpy()
        if not np.isfinite(pixels).all():
            raise ValueError('Invalid model output')
        if mask is None:
            out[core] = pixels
        else:
            selected = mask[core]!=0
            out[core][selected] = pixels[selected]
    out.flush()


def run(operation,tmp):
    try:
        process(operation,Path(tmp),'cuda' if torch.cuda.is_available() else 'cpu')
        return
    except torch.cuda.OutOfMemoryError:
        print('>GPU memory full / CPU')
    release()
    process(operation,Path(tmp),'cpu')


if __name__=='__main__':
    torch.set_num_threads(min(8,torch.get_num_threads()))
    if sys.argv[1:] == ['serve']:
        for line in sys.stdin:
            operation,tmp=json.loads(line)
            run(operation,tmp)
            print('@done',flush=True)
    else:
        run(*sys.argv[1:])
