"""Optional, versioned local inference environment, separate from the editor."""
import atexit
import threading
from collections import deque
import hashlib
import platform
import sys
import tarfile
from app_paths import data_dir
import json
import os
from pathlib import Path
import shutil
import ssl
import subprocess
import tempfile
import urllib.request
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
SETTING = data_dir()/'ai-path.txt'
EMBED = ('https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip',
         '4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3')
TORCH = {
    'cpu': '0bc887068772233f532b51a3e8c8cfc682ae62bef74bf4e0c53526c8b9e4138f',
    'cu118': '80855ec840b7b06372ff43535d01393a8ec101842618d1f9ed629572b52aed71',
}
MODELS = {
    'big-lama.pt': ('https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt',
                    '344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9'),
    'scunet.pth': ('https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth',
                   'fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e'),
    'yunet.onnx': ('https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx',
                   '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),
    'scratch.pt': ('https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life/releases/download/v1.0/global_checkpoints.zip',
                   'b2d7ab04e9b3885c6b1991bb7a0b823129dd6e3ac078a9fd059ebd2a7ba59a95'),
}
EXTRA_MODELS = {
    'gfpgan': ('https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.4.pth',
               'e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad'),
    'ddcolor': ('https://huggingface.co/piddnad/DDColor-models/resolve/main/ddcolor_modelscope.pth',
                '17c460d7e55b32a598370621d77173be59e03c24b0823f06821db23a50c263ce'),
    'realesrgan': ('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth',
                   '49fafd45f8fd7aa8d31ab2a22d14d91b536c34494a5cfe31eb5d89c2fa266abb'),
}
RUNTIME = 'python312-torch271'
EXTENSIONS = 'extras-1'
INSTALL_NOTE = 'Открой «Очистка» → «Установить модели ИИ» для установки пакета.'


class Cancelled(Exception):
    pass


def target():
    machine = platform.machine().lower()
    arch = {'amd64':'x86_64','aarch64':'arm64'}.get(machine,machine)
    return f'{sys.platform}-{arch}'


def interpreter(root):
    return root/RUNTIME/('python.exe' if sys.platform=='win32' else 'python/bin/python3.12')


def directory():
    # Keep valid existing installations, including packages on a different disk.
    try:
        path = Path(SETTING.read_text(encoding='utf8').strip())
        if path.is_absolute() and path.is_dir() and (path/'.photorect').is_file():
            return path
    except (OSError,UnicodeError,ValueError):
        pass
    return SETTING.parent/'AI'


def ready():
    path = directory()
    return interpreter(path).is_file() and all((path/name).is_file() for name in MODELS)


def packages(device):
    manifest = json.loads((HERE/'ai_wheels.json').read_text(encoding='utf8'))
    key = target()
    if key not in manifest:
        raise ValueError(f'Нет пакета ИИ для {key}. Классическая ретушь доступна.')
    deps = manifest[key]+manifest['common']
    if key=='win32-x86_64':
        url=f'https://download.pytorch.org/whl/{device}/torch-2.7.1%2B{device}-cp312-cp312-win_amd64.whl'
        return [EMBED,*deps,(url,TORCH[device])]
    if device!='cpu':
        raise ValueError('Для этой платформы доступна только установка CPU.')
    return deps


def verify(path, digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream, 'sha256').hexdigest() != digest:
            raise ValueError(f'Контрольная сумма {path.name} не совпала. Повтори установку.')


def fetch(url, target, report):
    context=ssl.create_default_context()
    if sys.platform=='darwin' and not context.get_ca_certs():
        import certifi
        context.load_verify_locations(certifi.where())
    with urllib.request.urlopen(url, timeout=120,context=context) as stream, target.open('wb') as out:
        total = int(stream.headers.get('Content-Length', 0))
        while block := stream.read(1024**2):
            out.write(block)
            report(f'Загрузка {target.name} • {out.tell()//1024**2} / {total//1024**2} МБ')


def unpack_runtime(folder, archives, report):
    folder.mkdir()
    destination = folder
    for path, digest in archives:
        report('Подготовка среды • '+path.name)
        verify(path, digest)
        if path.name.endswith('.tar.gz'):
            with tarfile.open(path,'r:gz') as archive:
                archive.extractall(folder,filter='data')
            destination = folder/'python/lib/python3.12/site-packages'
        else:
            with zipfile.ZipFile(path) as z:
                z.extractall(destination)


def install(root, device, report):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()) and not (root/'.photorect').exists():
        raise ValueError('Выбери пустую папку для пакета PhotoRect-AI.')
    (root/'.photorect').touch()
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        target = root/RUNTIME
        if not target.exists():
            if shutil.disk_usage(root).free < (12 if device=='cu118' else 5)*1024**3:
                raise ValueError('Недостаточно места для установки. Выбери другой диск.')
            archives = []
            for url, digest in packages(device):
                path = tmp/url.split('/')[-1]
                fetch(url, path, report)
                archives.append((path, digest))
            unpack_runtime(tmp/RUNTIME, archives, report)
            run_worker(tmp,'check',tmp,report)
            (tmp/RUNTIME).rename(target)
            for path,_ in archives:
                path.unlink()
        for name,(url,digest) in MODELS.items():
            target = root/name
            if target.exists():
                try:
                    verify(target,digest)
                    continue
                except ValueError:
                    pass
            path = tmp/name
            if name=='scratch.pt':
                archive = tmp/'Microsoft.zip'
                fetch(url, archive, report)
                report('Извлечение модели царапин…')
                with zipfile.ZipFile(archive) as z, z.open('checkpoints/detection/FT_Epoch_latest.pt') as data, path.open('wb') as out:
                    shutil.copyfileobj(data,out)
            else:
                fetch(url,path,report)
            verify(path,digest)
            path.replace(target)
    activate(root,report)


def activate(root,report):
    run_worker(root, 'check', root, report)
    SETTING.parent.mkdir(parents=True,exist_ok=True)
    SETTING.write_text(str(root.resolve()), encoding='utf8')


def missing_extras(models):
    return sorted(mode for mode in models if mode in EXTRA_MODELS and not extra_ready(mode))


def extra_ready(mode):
    root=directory()
    return ready() and (root/EXTENSIONS).is_dir() and (root/(mode+'.pth')).is_file()


def install_extra(mode,report):
    if not ready():raise ValueError(INSTALL_NOTE)
    root=directory()
    url,digest=EXTRA_MODELS[mode]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp=Path(tmp)
        if not (root/EXTENSIONS).exists():
            specs=json.loads((HERE/'ai_wheels.json').read_text(encoding='utf8'))['extras']
            deps=specs['common']+specs[target()]
            if sys.platform=='win32' and 'cu118' in (root/RUNTIME/'torch/version.py').read_text(encoding='utf8'):
                deps[-1]=specs['cu118']
            archives=[]
            for source,sha in deps:
                path=tmp/source.split('/')[-1]
                fetch(source,path,report)
                archives.append((path,sha))
            unpack_runtime(tmp/EXTENSIONS,archives,report)
            (tmp/EXTENSIONS).rename(root/EXTENSIONS)
        name=mode+'.pth'
        try:
            verify(root/name,digest)
        except (OSError,ValueError):
            fetch(url,tmp/name,report)
            verify(tmp/name,digest)
            (tmp/name).replace(root/name)


def _launch(root, *args):
    cmd = [str(interpreter(root)), '-I', '-u', str(HERE/'ai_worker.py'), *args]
    env=os.environ.copy()
    if sys.platform=='linux' and getattr(sys,'frozen',False):
        env.pop('LD_LIBRARY_PATH',None)
        if 'LD_LIBRARY_PATH_ORIG' in env:
            env['LD_LIBRARY_PATH']=env['LD_LIBRARY_PATH_ORIG']
    return subprocess.Popen(cmd,cwd=root,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT,encoding='utf8',errors='replace',
                            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))


def _read(proc,report,once=False):
    lines=deque(maxlen=3)
    for line in proc.stdout:
        if not once and line.strip()=='@done':return
        if line.startswith('>'):
            status=line[1:].strip()
            for name,label in [('noise','Шумоподавление'),('lama','LaMa'),('scratch','Поиск царапин')]:
                if status.startswith(name+' /'):
                    status=label+status[len(name):].replace(' of ',' из ')
            report(status)
        else:
            lines.append(line.strip())
    if proc.wait() or not once:
        raise ValueError('Ошибка модуля ИИ. '+' '.join(lines)[-550:])


class Worker:
    """Serialize inference. Drop the model and its runtime after two idle minutes."""
    def __init__(self):
        self.lock=threading.Lock()
        self.proc=self.root=self.timer=None

    def _stop(self):
        if self.timer:self.timer.cancel()
        if self.proc is not None:
            p=self.proc
            if p.poll() is None:p.kill()
            p.wait()
            p.stdout.close()
            p.stdin.close()
        self.proc=self.root=self.timer=None

    def close(self):
        with self.lock:
            self._stop()

    def _expire(self):
        with self.lock:
            if self.timer is threading.current_thread():
                self._stop()

    def run(self,root,mode,tmp,report):
        with self.lock:
            if self.timer:self.timer.cancel()
            try:
                if self.root!=root or self.proc is None or self.proc.poll() is not None:
                    self._stop()
                    self.proc=_launch(root,'serve')
                    self.root=root
                self.proc.stdin.write(json.dumps([mode,str(tmp.resolve())])+'\n')
                self.proc.stdin.flush()
                _read(self.proc,report)
            except BaseException:
                self._stop()
                raise
            self.timer=threading.Timer(120,self._expire)
            self.timer.daemon=True
            self.timer.start()


worker=Worker()
atexit.register(worker.close)


def run_worker(root,mode,tmp,report):
    if mode!='check':
        return worker.run(root,mode,tmp,report)
    # An installer must be able to rename its temporary environment immediately.
    with _launch(root,mode,str(tmp)) as proc:
        try:_read(proc,report,once=True)
        finally:
            if proc.poll() is None:proc.kill()


def infer(mode, image, report, mask=None):
    if not ready():
        raise ValueError(INSTALL_NOTE)
    root = directory()
    shape=image.shape
    if mode in EXTRA_MODELS:
        install_extra(mode,report)
        if mode=='ddcolor':shape=(*shape[:2],3)
        if mode=='realesrgan':shape=(shape[0]*2,shape[1]*2,*shape[2:])
    else:
        model = {'lama':'big-lama.pt','scratch':'scratch.pt','noise':'scunet.pth'}[mode]
        report('Подготовка модели • '+model)
        verify(root/model,MODELS[model][1])
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp = Path(tmp)
        np.save(tmp/'input.npy',image,allow_pickle=False)
        if mask is not None:
            np.save(tmp/'mask.npy',mask,allow_pickle=False)
        run_worker(root,mode,tmp,report)
        report('Чтение результата…')
        result = np.load(tmp/'output.npy',allow_pickle=False)
        if result.shape!=shape or result.dtype!=image.dtype:
            raise ValueError('Модель вернула неверный размер изображения.')
        return result
