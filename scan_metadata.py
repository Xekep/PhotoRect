"""Move compatible descriptive metadata without re-encoding the pixel stream."""
from pathlib import Path
import struct
import zlib

import numpy as np
from PIL import Image, TiffImagePlugin

# No old orientation, thumbnail, GPS coordinates or device serial numbers.
DESCRIPTION = (270, 271, 272, 305, 306, 315, 33432)
CAPTURE = (33434, 33437, 34855, 36867, 36868, 37380, 37385, 37386, 42036)


def read(path, turns=0):
    if not path:
        return {}
    try:
        with Image.open(Path(path)) as im:
            src = im.getexif()
            tags = {k:src[k] for k in DESCRIPTION if k in src}
            camera = src.get_ifd(34665) if 34665 in src else {}
            photo = {k:camera[k] for k in CAPTURE if k in camera}
            if photo:
                tags[34665] = photo
            dpi = im.info.get('dpi')
            if src.get(296) in (2,3) and src.get(282) and src.get(283):
                factor = 2.54 if src[296] == 3 else 1.
                dpi = float(src[282])*factor, float(src[283])*factor
            if dpi and all(1 < d <= 65535 for d in dpi):
                if (turns + (src.get(274,1) in (5,6,7,8))) % 2:
                    dpi = dpi[::-1]
                tags.update({282:float(dpi[0]), 283:float(dpi[1]), 296:2})
            icc = im.info.get('icc_profile')
            if isinstance(icc,bytes) and len(icc) >= 128:
                tags[34675] = icc
            return tags
    except (OSError, ValueError, TypeError, SyntaxError, ZeroDivisionError, struct.error):
        return {}


def _tiff(data, tags):
    # Keep every original strip offset. Append a merged IFD pointing at the
    # compressed pixels, then change only the header's directory pointer.
    endian = '<' if data[:2] == b'II' else '>'
    pos = struct.unpack_from(endian+'I',data,4)[0]
    count = struct.unpack_from(endian+'H',data,pos)[0]
    entries = {}
    for j in range(count):
        start = pos+2+12*j
        tag = struct.unpack_from(endian+'H',data,start)[0]
        if tag not in tags:
            entries[tag] = data[start:start+12]
    directory = TiffImagePlugin.ImageFileDirectory_v2(bytes(data[:8]))
    for k,v in tags.items():
        directory[k] = v
    start = len(data) + len(data)%2
    extra = directory.tobytes(start+12*len(entries))
    for j in range(len(tags)):
        offset = 2+12*j
        tag = struct.unpack_from(endian+'H',extra,offset)[0]
        entries[tag] = extra[offset:offset+12]
    return b''.join([data[:4], struct.pack(endian+'I',start), memoryview(data)[8:],
                     b'\0'*(start-len(data)), struct.pack(endian+'H',len(entries)),
                     *(entries[k] for k in sorted(entries)), extra[2+12*len(tags):]])


def _png(kind, payload):
    return struct.pack('>I',len(payload))+kind+payload+struct.pack('>I',zlib.crc32(kind+payload))


def _riff(kind, payload):
    return kind+struct.pack('<I',len(payload))+payload+b'\0'*(len(payload)%2)


def attach(packed, image, mode, source, turns):
    tags = read(source,turns)
    icc = tags.pop(34675,b'')
    if icc[16:20] != (b'GRAY' if image.ndim == 2 else b'RGB '):
        icc = b''
    if not tags and not icc:
        return packed
    data = memoryview(packed).cast('B')
    if mode == 'tiff':
        if icc:
            tags[34675] = icc
        return np.frombuffer(_tiff(data,tags),np.uint8)
    exif = Image.Exif()
    exif.update(tags)
    raw = exif.tobytes() if tags else b''
    dpi = (tags[282],tags[283]) if 282 in tags else None
    parts = []
    if mode == 'png':
        parts.append(data[:33])
        if dpi:
            parts.append(_png(b'pHYs',struct.pack('>IIB',*(round(n/.0254) for n in dpi),1)))
        if icc:
            parts.append(_png(b'iCCP',b'ICC\x00\x00'+zlib.compress(icc)))
        if raw:
            parts.append(_png(b'eXIf',raw[6:]))
        parts.append(data[33:])
    elif mode == 'webp':
        # OpenCV lossless output is a simple VP8L bitstream.
        h,w = image.shape[:2]
        flags = (32 if icc else 0) | (8 if raw else 0)
        header = bytes([flags,0,0,0])+(w-1).to_bytes(3,'little')+(h-1).to_bytes(3,'little')
        parts = [b'WEBP',_riff(b'VP8X',header)]
        if icc:
            parts.append(_riff(b'ICCP',icc))
        parts.append(data[12:])
        if raw:
            parts.append(_riff(b'EXIF',raw[6:]))
        parts = [b'RIFF',struct.pack('<I',sum(map(len,parts))),*parts]
    else:
        pos = 2
        if data[6:11] == b'JFIF\0':
            pos = 4+int.from_bytes(data[4:6],'big')
        if dpi and pos >= 18:
            parts.extend((data[:13],struct.pack('>BHH',1,*map(round,dpi)),data[18:pos]))
        else:
            parts.append(data[:pos])
        if raw and len(raw) <= 65533:
            parts.extend((b'\xff\xe1',struct.pack('>H',len(raw)+2),raw))
        n = (len(icc)+65518)//65519
        if 0 < n <= 255:
            for j in range(n):
                block = icc[j*65519:(j+1)*65519]
                parts.extend((b'\xff\xe2',struct.pack('>H',len(block)+16),b'ICC_PROFILE\0',bytes([j+1,n]),block))
        parts.append(data[pos:])
    return np.frombuffer(b''.join(parts),np.uint8)
