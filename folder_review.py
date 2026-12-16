"""Folder review storage and export. Worker code never touches the live editor."""
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from zipfile import ZipFile

import numpy as np

import app_paths
from border_detector import QuadProposal
from photo_core import FORMATS, export_image, validate_project
from photo_jobs import RenderPlan, finish_options, read_source, render_frame

EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp', '.webp'}
STATES = {'new': 'Не проверено', 'check': 'Проверить', 'work': 'В работе',
          'ready': 'Готово', 'skip': 'Пропуск'}


def signature(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def scan_files(folder):
    def key(path):
        return [int(s) if s.isdigit() else s for s in re.split(r'([0-9]+)', path.name.casefold())]
    return sorted((p for p in folder.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file()), key=key)


def cache_file(path):
    key = hashlib.sha256(os.fsencode(os.path.normcase(str(path.absolute())))).hexdigest()
    return app_paths.data_dir() / 'Reviews' / (key + '.zip')


def initial_states(frames):
    scan = len(frames) > 1 and frames[0].origin == 'Фото на скане'
    items = frames if scan else frames[:1]
    return ['check' if p.original is not None or p.origin == 'Весь кадр' or
            p.evidence < .21 or p.score < 1.18 else 'new' for p in items] or ['check']


def pack_candidates(items):
    def points(arr):
        return None if arr is None else arr.tolist()
    return [dict(corners=points(p.corners), score=float(p.score), evidence=float(p.evidence),
                 origin=p.origin, curves=points(p.curves), original=points(p.original)) for p in items]


def unpack_candidates(items):
    def points(arr):
        return None if arr is None else np.asarray(arr, np.float32)
    return [QuadProposal(points(p['corners']), p['score'], p['evidence'], p['origin'],
                         points(p['curves']), points(p['original'])) for p in items]


def edits_by_index(project):
    frames = project.get('scan_frames', [])
    active = project.get('scan_index', 0)
    for i in range(max(1, len(frames))):
        yield project if i == active else frames[i].get('edits', {})


def _summary(archive):
    info = json.loads(archive.read('review.json'))
    if (info['version'] != 1 or not 1 <= len(info['states']) <= 32 or
            any(s not in STATES for s in info['states'])):
        raise ValueError('Неверная версия или статусы очереди.')
    return info


def summary(path):
    target = cache_file(path)
    if target.is_file():
        with ZipFile(target) as archive:
            info = _summary(archive)
        if info['source'] == signature(path):
            return info['states'], target.stat().st_mtime_ns
    return [], 0


def save_review(path, stamp, states, views, project, *, target=None):
    """A detached snapshot is consumed once. Keep the last good file on any failure."""
    target = target or cache_file(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(version=1, source=stamp, states=states, views=views, original=str(path))
    if len(states) != max(1, len(project['scan_frames'])):
        raise ValueError('Изменилась нумерация кадров.')
    temporary = tempfile.NamedTemporaryFile(dir=target.parent, delete=False)
    try:
        with temporary, ZipFile(temporary, 'w') as archive:
            archive.writestr('review.json', json.dumps(meta))
            for idx, entry in enumerate(edits_by_index(project)):
                mask = entry.pop('_mask', None)
                glare = entry.pop('_glare', None)
                # Arrays stay binary. No pickle or lossy image conversion.
                arrays = [mask, *(glare or ())]
                for k, array in enumerate(arrays):
                    if array is not None:
                        with archive.open(f'{idx}-{k}.npy', 'w', force_zip64=True) as stream:
                            np.save(stream, array, allow_pickle=False)
            validate_project(project)
            archive.writestr('project.json', json.dumps(project, ensure_ascii=False))
        os.replace(temporary.name, target)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def load_review(path, stamp, *, target=None):
    target = target or cache_file(path)
    if not target.is_file():
        return None
    with ZipFile(target) as archive:
        info = _summary(archive)
        if info['source'] != stamp:
            return None
        data = validate_project(json.loads(archive.read('project.json')))
        if len(info['views']) != len(info['states']):
            raise ValueError('Нет настроек просмотра для части кадров.')
        if len(info['states']) != max(1, len(data['scan_frames'])):
            raise ValueError('Не совпадает число рамок в очереди.')
        for idx, entry in enumerate(edits_by_index(data)):
            def array(k):
                with archive.open(f'{idx}-{k}.npy') as stream:
                    return np.load(stream, allow_pickle=False)
            if f'{idx}-0.npy' in archive.namelist():
                entry['_mask'] = array(0)
            if f'{idx}-1.npy' in archive.namelist():
                entry['_glare'] = (array(1), array(2))
        return info, data


@dataclass
class Scan:
    path: Path
    states: list
    error: str = ''
    prepared: tuple | None = None

    def read(self, report):
        stamp = signature(self.path)
        saved = load_review(self.path, stamp)
        if saved:
            result = read_source(self.path, report, saved[1])
        else:
            prepared = self.prepared
            if prepared and prepared[0] == stamp:
                from photo_core import load_rgb, fit_image
                report('Загрузка скана…')
                src = load_rgb(self.path)
                result = src, fit_image(src, 1900)[0], prepared[1]
            else:
                result = read_source(self.path, report)
        if signature(self.path) != stamp:
            raise ValueError('Исходный файл изменился во время чтения.')
        return stamp, saved, result


def open_scans(folder):
    scans, last, newest = [], 0, 0
    for path in scan_files(folder):
        try:
            states, modified = summary(path)
            if modified > newest:
                newest, last = modified, len(scans)
            scans.append(Scan(path, states))
        except Exception as exc:
            scans.append(Scan(path, [], str(exc)))
    if not scans:
        raise ValueError('В папке нет поддерживаемых фотографий.')
    return scans, last


def prepare(scan):
    """Only outlines and suggested turns survive background analysis."""
    stamp = signature(scan.path)
    _, _, proposals = read_source(scan.path, lambda _: None)
    return stamp, proposals


def next_pending(scans, index, frame):
    order = [(i, j) for i, scan in enumerate(scans) if not scan.error
             for j in range(len(scan.states) or 1)]
    pivot = (index, frame)
    for i, j in [p for p in order if p > pivot] + [p for p in order if p < pivot]:
        states = scans[i].states
        if not states or states[j] not in ('ready', 'skip'):
            return i, j
    return None


def check_export(selected, mode):
    extras = set()
    for path, states in selected:
        with ZipFile(cache_file(path)) as archive:
            info = _summary(archive)
            if info['source'] != signature(path) or info['states'] != states:
                raise ValueError(f'{path.name} • Скан или разметка изменились. Проверь фото заново.')
            data = validate_project(json.loads(archive.read('project.json')))
        if mode in ('jpeg', 'webp') and data.get('review_depth') == 16:
            raise ValueError(f'{path.name} • Для 16 бит выбери PNG, TIFF или JPEG без потерь.')
        for state, edit in zip(states, edits_by_index(data)):
            if state == 'ready':
                extras.update(k for k, v in zip(('gfpgan','ddcolor','realesrgan'), finish_options(edit)) if v)
    return extras


@dataclass(frozen=True)
class ActiveFrame:
    path: Path
    stamp: list
    index: int
    plan: RenderPlan


def export_ready(selected, folder, mode, quality, report, *, cached: ActiveFrame | None = None):
    """Reopen only approved scans. Abort if their files or approvals have changed."""
    total = sum(s.count('ready') for _, s in selected)
    count = 0
    for path, states in selected:
        try:
            report(f'Загрузка {path.name}…')
            stamp = signature(path)
            saved = load_review(path, stamp)
            if not saved or saved[0]['states'] != states:
                raise ValueError('Скан или разметка изменились. Проверь фото заново.')
            data = saved[1]
            plan = None
            if cached and cached.path == path and cached.stamp == stamp and not data.get('rotate'):
                plan = cached.plan
            src, small, (q, curves, frames, active) = read_source(
                path, report, data, source=plan.source if plan else None)
            if signature(path) != stamp:
                raise ValueError('Скан изменился при чтении.')
            if mode in ('jpeg', 'webp') and src.dtype == np.uint16:
                raise ValueError('Для 16 бит выбери PNG, TIFF или JPEG без потерь.')
            h, w = src.shape[:2]
            ph, pw = small.shape[:2]
            factor = np.float32([(w-1)/(pw-1), (h-1)/(ph-1)])
            if not frames:
                frames = [QuadProposal(q, 3., .85, 'Фото', curves)]
            for j, (frame, edits) in enumerate(zip(frames, edits_by_index(data))):
                if states[j] != 'ready':
                    continue
                def stage(note):
                    report(f'{count+1} из {total} • {path.name} №{j+1} • {note}')
                stage('Обработка…')
                turns = data['scan_frames'][j]['turns'] if data['scan_frames'] else data['result_turns']
                image = render_frame(src, frame, factor, turns, edits, stage,
                                     active_plan=plan if plan and cached.index == j else None)
                stage('Сохранение…')
                base = f'{path.stem}_{j+1:02d}'
                ext = FORMATS[mode][1]
                dest = folder / (base + ext)
                serial = 1
                while dest.exists():
                    serial += 1
                    dest = folder / f'{base}_{serial}{ext}'
                export_image(dest, image, mode, quality, source=path, turns=turns)
                del image
                count += 1
            del src, small, data, saved, edits
        except Exception as exc:
            import ai_pack
            if isinstance(exc, ai_pack.Cancelled):
                raise
            raise ValueError(f'{path.name} • {exc}\nСохранено {count} из {total}.') from exc
    return count
