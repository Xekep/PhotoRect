"""Build and verify the portable, windowed x64 executable."""
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from version import VERSION

DIST = ROOT / 'dist'
EXE = DIST / 'PhotoRect.exe'
BUILD = ROOT / 'build'


def windows_version():
    numbers = tuple(map(int, VERSION.split('.'))) + (0,)
    entries = {'FileDescription':'PhotoRect', 'FileVersion':VERSION,
               'ProductName':'PhotoRect', 'ProductVersion':VERSION,
               'OriginalFilename':EXE.name, 'InternalName':'PhotoRect'}
    strings = ', '.join(f'StringStruct({k!r}, {v!r})' for k, v in entries.items())
    path = BUILD / 'version.txt'
    path.write_text(f"""VSVersionInfo(
        ffi=FixedFileInfo(filevers={numbers}, prodvers={numbers}, mask=63,
            flags=0, OS=0x40004, fileType=1, subtype=0, date=(0,0)),
        kids=[StringFileInfo([StringTable('040904B0', [{strings}])]),
              VarFileInfo([VarStruct('Translation', [1033, 1200])])])""", encoding='utf-8')
    return path


def collect_licenses():
    folder = BUILD / 'licenses'
    folder.mkdir(exist_ok=True)
    (folder/'PhotoRect.txt').write_bytes((ROOT/'LICENSE').read_bytes())
    (folder/'Python.txt').write_bytes((Path(sys.base_prefix)/'LICENSE.txt').read_bytes())
    for path in (Path(sys.base_prefix)/'tcl').glob('*/license.terms'):
        (folder/(path.parent.name+'-license.txt')).write_bytes(path.read_bytes())
    for name in ('numpy','Pillow','opencv-python','imagecodecs','tkinterdnd2',
                 'scikit-image','scipy','networkx','lazy-loader','tifffile','imageio','packaging'):
        dist = importlib.metadata.distribution(name)
        for file in dist.files or []:
            if file.name.upper().startswith(('LICENSE','COPYING','NOTICE')):
                dest = folder / (name + '-' + '-'.join(file.parts))
                dest.write_bytes(dist.locate_file(file).read_bytes())
    return folder


def verify(executable):
    import pefile
    with pefile.PE(str(executable), fast_load=True) as pe:
        if pe.OPTIONAL_HEADER.Subsystem != 2 or pe.FILE_HEADER.Machine != 0x8664:
            raise RuntimeError('Expected Windows GUI, AMD64')
    with tempfile.TemporaryDirectory() as temp:
        result = subprocess.run([str(executable),'--self-test'], cwd=temp, timeout=180)
        log = Path(temp)/'photorect-self-test.log'
        if log.exists():
            print(log.read_text(encoding='utf-8'), file=sys.stderr)
        result.check_returncode()
    print('Windows GUI x64, Tk, drag-and-drop, codecs and retouch OK', flush=True)


def main():
    if sys.platform != 'win32' or platform.machine().lower() not in ('amd64','x86_64'):
        raise SystemExit('Build on Windows x64.')
    BUILD.mkdir(exist_ok=True)
    flags = ['--clean', '--noconfirm', '--onefile', '--windowed', '--noupx',
             '--name', 'PhotoRect', '--specpath', str(BUILD),
             '--distpath', str(DIST), '--workpath', str(BUILD/'work'),
             '--version-file', str(windows_version()), '--icon', str(ROOT/'PhotoRect.ico'),
             '--add-data', f'{ROOT / "PhotoRect.ico"};.',
             '--add-data', f'{collect_licenses()};licenses',
             '--add-data', f'{ROOT / "ai_worker.py"};.',
             '--add-data', f'{ROOT / "ai_wheels.json"};.',
             '--collect-data', '_skimage2', '--collect-data', 'skimage',
             '--copy-metadata', 'scikit-image',
             '--exclude-module', 'pytest', '--exclude-module', 'IPython']
    for name in ('imagecodecs._jpeg','imagecodecs._shared','imagecodecs._shared_cython',
                 'skimage.restoration.inpaint','_skimage2.restoration.inpaint','PIL._tkinter_finder'):
        flags.extend(['--hidden-import', name])
    subprocess.run([sys.executable,'-m','PyInstaller',*flags,str(ROOT/'windows_app.py')],
                   cwd=ROOT, check=True)
    verify(EXE)
    with EXE.open('rb') as stream:
        digest = hashlib.file_digest(stream,'sha256').hexdigest()
    (DIST/'PhotoRect.exe.sha256').write_text(f'{digest}  {EXE.name}\n',encoding='ascii',newline='\n')
    print(f'{EXE}   {digest}')


if __name__ == '__main__':
    main()
