"""Local disposable cache. Only primary model outputs, never identity assignments."""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
import zlib
from dataclasses import asdict, fields
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import numpy as np

# Bump only when primary face analysis / serialization changes.
SCHEMA = 1
MAX_BYTES = 512 * 1024 * 1024
DEFAULT_DAYS = 30
NON_ANALYSIS = {'workflow', 'match_threshold', 'ambiguity_margin', 'decode_workers',
                'inference_workers', 'recursive', 'verbose_diagnostics', 'select_best_series',
                'write_xmp_tags', 'xmp_mark_best', 'series_max_gap_seconds',
                'series_max_filename_gap', 'reference_consistency_warn', 'preference_path',
                'preference_mode', 'require_gpu', 'cache_max_mib', 'cache_days', 'search_depth',
                'gpu_memory_safe_mode', 'gpu_memory_budget_gib'}


def cache_path():
    return Path(os.environ.get('LOCALAPPDATA', Path.home())) / 'ChildFaceFinder' / 'analysis_cache.sqlite3'


def file_stamp(path):
    try:
        s = path.stat()
        return f'{s.st_size}:{s.st_mtime_ns}:{s.st_ctime_ns}'
    except OSError:
        return None


def pixel_hash(image):
    a = np.ascontiguousarray(image)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode('ascii'))
    h.update(memoryview(a).cast('B'))
    return h.hexdigest()


def signature(settings, engine, references, model_dir):
    if not engine.provider:
        return None
    models = sorted(model_dir.glob('*.onnx'))
    if not models:
        return None
    preference = None if references else engine.preference_model
    pref_files = []
    if preference is not None:
        scorer = preference.model
        for backend in (scorer.public, scorer.personal):
            if backend is not None:
                for name in ('model_path', 'proto_path', 'meta_path'):
                    p = getattr(backend, name, None)
                    if p is not None:
                        pref_files.append(Path(p))
    versions = {}
    for name in ('numpy', 'opencv-python', 'opencv-python-headless', 'Pillow', 'pillow-heif',
                 'rawpy', 'insightface', 'onnxruntime', 'onnxruntime-gpu'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            pass
    cfg = {f.name: getattr(settings, f.name) for f in fields(settings) if f.name not in NON_ANALYSIS}
    data = {'schema': SCHEMA, 'references': references, 'settings': cfg,
            'provider': engine.provider, 'versions': versions,
            'models': [(str(p.resolve()), file_stamp(p)) for p in models + pref_files],
            'preference': None if preference is None else preference.model.effective_mode,
            'code': [hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
                     for p in ('image_loader.py', 'preference_model.py')]}
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def pack(analysis):
    data = {k: v for k, v in asdict(analysis).items() if k not in ('path', 'faces', 'source_stamp')}
    data['faces'] = []
    for f in analysis.faces:
        row = asdict(f)
        row['embedding'] = np.asarray(f.embedding, dtype=np.float32).tolist()
        data['faces'].append(row)
    return zlib.compress(json.dumps(data, allow_nan=False, separators=(',', ':')).encode(), 3)


def unpack(blob, path, analysis_class, face_class):
    data = json.loads(zlib.decompress(blob))
    faces = []
    for f in data.pop('faces'):
        f['embedding'] = np.asarray(f['embedding'], dtype=np.float32)
        if (f['embedding'].ndim != 1 or not np.isfinite(f['embedding']).all()
                or (not f['embedding'].size and not f.get('analysis_skipped'))
                or (f.get('analysis_skipped') and f['embedding'].size)):
            raise ValueError('invalid cached embedding')
        for name in ('bbox', 'raw_bbox', 'pose'):
            if f[name] is not None:
                f[name] = tuple(f[name])
        faces.append(face_class(**f))
    if data['image_size'] is not None:
        data['image_size'] = tuple(data['image_size'])
    return analysis_class(path=path, faces=faces, **data)


class AnalysisCache:
    def __init__(self, path, key, log, max_bytes=MAX_BYTES, days=DEFAULT_DAYS):
        self.max_bytes, self.days = max_bytes, days
        self.key, self.log = key, log
        self.db = None
        self.hits = self.pixel_hits = self.misses = self.saved = self.errors = 0
        self.pending = 0
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.db = sqlite3.connect(path, timeout=1)
            self.db.execute('PRAGMA journal_mode=WAL')
            self.db.execute('PRAGMA secure_delete=ON')
            self.db.execute('CREATE TABLE IF NOT EXISTS analyses (path TEXT, signature TEXT, stamp TEXT, pixels TEXT, data BLOB, used INTEGER, PRIMARY KEY(path,signature))')
            self.db.commit()
            self.prune()
        except (OSError, sqlite3.Error) as exc:
            self.fail(exc)

    def fail(self, exc):
        self.errors += 1
        if self.errors == 1:
            self.log(f'Кэш анализа: ошибка, продолжение без кэша ({exc})')
        if self.db is not None:
            try:
                self.db.close()
            except sqlite3.Error:
                pass
        self.db = None

    @staticmethod
    def path_key(path):
        return os.path.normcase(os.path.abspath(path))

    def get(self, path, stamp, pixels, analysis_class, face_class):
        if self.db is None or stamp is None:
            return None
        try:
            row = self.db.execute('SELECT stamp,pixels,data FROM analyses WHERE path=? AND signature=?',
                                  (self.path_key(path), self.key)).fetchone()
            if row is None or (row[0] != stamp if pixels is None else row[1] != pixels):
                return None
            value = unpack(row[2], path, analysis_class, face_class)
            self.db.execute('UPDATE analyses SET stamp=?,used=? WHERE path=? AND signature=?',
                            (stamp, int(time.time()), self.path_key(path), self.key))
            self.changed()
            if pixels is None:
                self.hits += 1
            else:
                self.pixel_hits += 1
            return value
        except (ValueError, KeyError, TypeError, OverflowError, zlib.error, UnicodeError) as exc:
            self.log(f'Кэш анализа: повреждённая запись {path.name}, повторный анализ ({exc})')
            return None
        except sqlite3.Error as exc:
            self.fail(exc)
            return None

    def put(self, path, stamp, pixels, value):
        if self.db is None or stamp is None or pixels is None or value.error or not value.cacheable:
            return
        try:
            data = pack(value)
            self.db.execute('INSERT OR REPLACE INTO analyses VALUES (?,?,?,?,?,?)',
                            (self.path_key(path), self.key, stamp, pixels, data, int(time.time())))
            self.saved += 1
            self.changed()
        except (ValueError, TypeError, OverflowError) as exc:
            self.log(f'Кэш анализа: запись {path.name} пропущена ({exc})')
        except sqlite3.Error as exc:
            self.fail(exc)

    def changed(self):
        self.pending += 1
        if self.pending >= 32:
            self.db.commit()
            self.pending = 0

    def prune(self):
        if self.db is None:
            return
        self.db.commit()
        cutoff = int(time.time()) - self.days * 86400
        removed = self.db.execute('DELETE FROM analyses WHERE used < ?', (cutoff,)).rowcount if self.days else 0
        total = self.db.execute('SELECT coalesce(sum(length(data)),0) FROM analyses').fetchone()[0]
        if total > self.max_bytes:
            for rowid, size in self.db.execute('SELECT rowid,length(data) FROM analyses ORDER BY used,rowid').fetchall():
                self.db.execute('DELETE FROM analyses WHERE rowid=?', (rowid,))
                removed += 1
                total -= size
                if total <= self.max_bytes * .9:
                    break
        self.db.commit()
        # Reclaim disk space after meaningful eviction; never discard live rows.
        if removed:
            self.log(f'Автоочистка кэша: удалено={removed}; данные={total / 1048576:.1f} МиБ')
            pages = self.db.execute('PRAGMA page_count').fetchone()[0]
            free = self.db.execute('PRAGMA freelist_count').fetchone()[0]
            if free and free >= pages * .2:
                self.db.execute('VACUUM')
            self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')

    def refresh_pixels(self, path, old_stamp, new_stamp, pixels):
        if self.db is None or not old_stamp or not new_stamp or not pixels:
            return 0
        try:
            cursor = self.db.execute('UPDATE analyses SET stamp=? WHERE path=? AND stamp=? AND pixels=?',
                                     (new_stamp, self.path_key(path), old_stamp, pixels))
            self.changed()
            return cursor.rowcount
        except sqlite3.Error as exc:
            self.fail(exc)
            return 0

    def close(self, report=True):
        if self.db is not None:
            try:
                self.prune()
                self.db.close()
            except sqlite3.Error as exc:
                self.fail(exc)
            self.db = None
        if report:
            self.log(f'Кэш анализа: по файлу={self.hits}; по пикселям={self.pixel_hits}; '
                     f'новый анализ={self.misses}; сохранено={self.saved}; ошибок={self.errors}')


def clear_cache(path=None):
    """Use SQLite locking; do not unlink an open WAL database."""
    path = path or cache_path()
    if not path.exists():
        return 0
    from contextlib import closing
    with closing(sqlite3.connect(path, timeout=1)) as db:
        db.execute('PRAGMA secure_delete=ON')
        db.execute('BEGIN IMMEDIATE')
        count = db.execute('DELETE FROM analyses').rowcount
        db.commit()
        db.execute('VACUUM')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    return count
