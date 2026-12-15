"""User-writable locations and portable photo references. No I/O on import."""
import os
from pathlib import Path, PureWindowsPath
import sys


def _base(name, fallback):
    value = Path(os.getenv(name) or '.')
    return value if value.is_absolute() else fallback


def data_dir():
    home = Path.home()
    if sys.platform == 'win32':
        base = _base('LOCALAPPDATA', home/'AppData'/'Local')
    elif sys.platform == 'darwin':
        base = home/'Library'/'Application Support'
    else:
        base = _base('XDG_DATA_HOME', home/'.local'/'share')
    return base/'PhotoRect'


def config_dir():
    if sys.platform == 'win32':
        return _base('APPDATA', Path.home()/'AppData'/'Roaming')/'PhotoRect'
    if sys.platform == 'darwin':
        return data_dir()
    return _base('XDG_CONFIG_HOME',Path.home()/'.config')/'PhotoRect'


def project_reference(source, project):
    try:
        return Path(os.path.relpath(source,Path(project).parent)).as_posix()
    except ValueError:  # Different Windows volumes
        return Path(source).as_posix()


def resolve_reference(project, reference):
    parent = Path(project).parent
    native = parent/reference
    if os.name == 'nt' or native.is_file():
        return native
    # Relative paths in Windows projects saved before 2.6.1.
    legacy = PureWindowsPath(reference)
    if not legacy.anchor:
        return parent.joinpath(*legacy.parts)
    return native
