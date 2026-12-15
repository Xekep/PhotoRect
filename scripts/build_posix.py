"""Create a native app on macOS or a Linux directory, then smoke test it."""
from pathlib import Path
import hashlib
import platform
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT/'dist'


def build():
    if sys.platform not in ('darwin','linux'):
        raise SystemExit('Для Windows запусти scripts/build_windows.py.')
    mac = sys.platform=='darwin'
    args = [sys.executable,'-m','PyInstaller','--clean','--noconfirm','--onedir',
            '--name','PhotoRect','--specpath',str(ROOT/'build'),'--noupx',
            '--collect-all','tkinterdnd2','--collect-data','skimage',
            '--copy-metadata','scikit-image','--collect-data','certifi',
            '--exclude-module','pytest','--exclude-module','IPython']
    if mac:
        args += ['--windowed','--osx-bundle-identifier','com.xekep.photorect']
    for file in ('ai_worker.py','ai_wheels.json','LICENSE'):
        args += ['--add-data',f'{ROOT/file}:.']
    for module in ('imagecodecs._jpeg','imagecodecs._jpeg8','imagecodecs._jpegsof3',
                   'imagecodecs._shared','imagecodecs._shared_cython',
                   'skimage.restoration.inpaint','PIL._tkinter_finder'):
        args += ['--hidden-import',module]
    subprocess.run([*args,str(ROOT/'windows_app.py')],cwd=ROOT,check=True)
    bundle=DIST/('PhotoRect.app' if mac else 'PhotoRect')
    binary=bundle/('Contents/MacOS/PhotoRect' if mac else 'PhotoRect')
    with tempfile.TemporaryDirectory() as tmp:
        result=subprocess.run([str(binary),'--self-test'],cwd=tmp,timeout=180)
        log=Path(tmp)/'photorect-self-test.log'
        if log.is_file():print(log.read_text(encoding='utf8'))
        result.check_returncode()
    package=DIST/f'PhotoRect-{platform.system()}-{platform.machine()}.tar.gz'
    with tarfile.open(package,'w:gz') as output:
        output.add(bundle,arcname=bundle.name)
    with package.open('rb') as f:
        digest=hashlib.file_digest(f,'sha256').hexdigest()
    package.with_suffix('.gz.sha256').write_text(f'{digest}  {package.name}\n',encoding='ascii')


if __name__=='__main__':
    build()
