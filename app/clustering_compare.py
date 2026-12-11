"""Read-only benchmark of discovery clustering. No inference and no metadata writes."""
from collections import Counter, defaultdict
from contextlib import closing
import csv
from datetime import datetime
from functools import partial
from pathlib import Path
import sqlite3
from time import perf_counter

from analysis_cache import AnalysisCache, cache_path, file_stamp, unpack
from experimental_clustering import average_groups
from identity_catalog import assign_identities, recognition_issues

SUFFIX = ':prefilter-v1-discover'
METHODS = [('4.9', None), ('Average-link', partial(average_groups, adaptive=False)),
           ('Adaptive Average-link', partial(average_groups, adaptive=True))]


def readonly_db(path):
    if not path.is_file():
        raise ValueError(f'Кэш не найден: {path}')
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
    db.execute('PRAGMA query_only=ON')
    return db


def matching_profiles(db, paths, cancel):
    """Only a single exact discover signature with complete file coverage.
    No cross-profile or reference cache mixing, no stale stamp fallback.
    """
    counts = Counter()
    stamps = {}
    for p in paths:
        cancel()
        stamp = file_stamp(p)
        if stamp is None:
            raise ValueError(f'Файл недоступен: {p}')
        stamps[p] = stamp
        for key, in db.execute('SELECT signature FROM analyses WHERE path=? AND stamp=?',
                                (AnalysisCache.path_key(p),stamp)):
            if key.endswith(SUFFIX):
                counts[key] += 1
    return counts, stamps


def read_analyses(db, paths, stamps, key, analysis_class, face_class, cancel):
    if not key.endswith(SUFFIX):
        raise ValueError('Нужен кэш максимального режима без эталонов')
    analyses = []
    for p in paths:
        cancel()
        row = db.execute('SELECT data FROM analyses WHERE path=? AND stamp=? AND signature=?',
                         (AnalysisCache.path_key(p),stamps[p],key)).fetchone()
        if row is None or file_stamp(p)!=stamps[p]:
            raise ValueError(f'Файл или запись кэша изменились: {p}. Повторите сравнение.')
        value = unpack(row[0], p, analysis_class, face_class)
        if value.error or not value.cacheable:
            raise ValueError(f'Некорректная запись кэша: {p}')
        analyses.append(value)
    return analyses


def load_cached(folder, recursive, cancel, choose, log):
    # Lazy import: these are data classes and file enumeration only. No engine
    # instance, model setup, inference, decoder or cache writer is constructed.
    from candidate_files import iter_candidate_files
    from engine import ImageAnalysis, FaceRecord
    paths = iter_candidate_files(folder, recursive)
    if not paths:
        raise ValueError('В папке нет фотографий')
    with closing(readonly_db(cache_path())) as db:
        db.execute('BEGIN')  # consistent SQLite read snapshot, including WAL
        counts, stamps = matching_profiles(db, paths, cancel)
        keys = sorted(k for k,v in counts.items() if v==len(paths))
        log(f'Фотографий в папке: {len(paths)}. Полных профилей кэша: {len(keys)}')
        if not keys:
            best = max(counts.values(), default=0)
            raise ValueError(f'Полного кэша максимального режима без эталонов нет: {best}/{len(paths)}. '
                             'Нужны актуальные записи единого профиля для всех файлов. '
                             'Сначала обработайте папку в основной программе. Кэш не очищайте. '
                             'Если использован старый совместимый кэш, записи нового формата могут отсутствовать.')
        key = keys[0] if len(keys)==1 else choose(keys)
        if key not in keys:
            raise RuntimeError('Сравнение отменено: профиль не выбран')
        log(f'Выбранный ключ кэша: {key}')
        return read_analyses(db,paths,stamps,key,ImageAnalysis,FaceRecord,cancel), key


def compare(analyses, folder, *, threshold, margin, min_face_px, blur_threshold, cancel, log):
    entries = [(a.path, f) for a in sorted(analyses,key=lambda a:(str(a.path).casefold(),str(a.path)))
               for f in sorted(a.faces,key=lambda f:(f.bbox,-f.det_score))]
    options = dict(min_face_px=min_face_px, blur_threshold=blur_threshold)
    eligible = [not recognition_issues(f,**options) for _,f in entries]
    anchors = [not recognition_issues(f,anchor=True,**options) for _,f in entries]
    runs = []
    for name,builder in METHODS:
        cancel()
        log('\n=== '+name+' ===')
        details = {}
        start = perf_counter()
        names, _, ids = assign_identities(analyses, folder, threshold, margin, cancel,
                                         details=details, log=log, dry_run=True,
                                         group_builder=builder, contextual=False,
                                         refine_series=False, **options)
        elapsed = perf_counter()-start
        labels = [ids.get(id(f),'') for _,f in entries]
        problems = [details.get(id(f),(None,)*6)[5] or '' for _,f in entries]
        sizes = Counter(x for x in labels if x)
        photo_ids = Counter((p,label) for (p,_),label in zip(entries,labels) if label)
        if any(v>1 for v in photo_ids.values()):
            raise RuntimeError('Нарушение ограничения: один ID несколько раз на кадре')
        stats = dict(groups=len(sizes), assigned=sum(sizes.values()),
                     singleton=sum(x==1 for x in sizes.values()),
                     multi=sum(x>1 for x in sizes.values()),
                     warnings=sum(x.startswith('похожие отдельные группы:') for x in problems),
                     unidentified=len(entries)-sum(sizes.values()),
                     photos_without_match=len(analyses)-len({p for (p,_),x in zip(entries,labels) if x}),
                     seconds=round(elapsed,3))
        log(f'Итог {name}: ID={stats["groups"]}; одиночных={stats["singleton"]}; '
            f'распознано={stats["assigned"]}; предупреждений={stats["warnings"]}; {elapsed:.3f} с')
        runs.append((name,stats,labels,problems,sizes))
    return entries,eligible,anchors,runs


def pair_agreement(a,b):
    # Label numbers are arbitrary. Compare co-clustered pairs among faces
    # assigned by both methods, not equality of generated identity strings.
    common = [(x,y) for x,y in zip(a,b) if x and y]
    ca,cb,cc = Counter(x for x,y in common),Counter(y for x,y in common),Counter(common)
    pairs = lambda c: sum(v*(v-1)//2 for v in c.values())
    both,pa,pb = pairs(cc),pairs(ca),pairs(cb)
    return len(common),both,pa-both,pb-both


def save_report(folder, key, options, result, logs, *, root=None):
    entries,eligible,anchors,runs = result
    root = root or cache_path().parent/'clustering_comparisons'
    root.mkdir(parents=True,exist_ok=True)
    out = root / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    out.mkdir()
    # Export coordinates and generated IDs only, never raw embeddings.
    with (out/'assignments.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Фото','Лицо','X1','Y1','X2','Y2','Уверенность','Опорное','Допустимое','ID вручную']+
                   [col for name,*_ in runs for col in (name+' ID',name+' причина')])
        photo_counts=Counter()
        for i,(p,face) in enumerate(entries):
            photo_counts[p]+=1
            w.writerow([str(p.relative_to(folder)),photo_counts[p],*face.bbox,face.det_score,int(anchors[i]),int(eligible[i]),'']+
                       [v for _,_,labels,problems,_ in runs for v in (labels[i],problems[i])])
    with (out/'groups.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerow(['Алгоритм','ID','Наблюдений','Фотографий'])
        for name,_,labels,_,sizes in runs:
            photos=defaultdict(set)
            for (p,_),label in zip(entries,labels):
                if label: photos[label].add(str(p.relative_to(folder)))
            for label,size in sizes.most_common():
                w.writerow([name,label,size,len(photos[label])])
    lines=['ChildFaceFinder — сравнение кластеризации 4.11',f'Папка: {folder}',f'Кэш: {key}',
           f'Параметры группировки: {options}',
           f'Детекций: {len(entries)}; допустимых: {sum(eligible)}; опорных: {sum(anchors)}',
           'Без существующего каталога, контекстных уточнений и повторной детекции. ID не сопоставимы по номеру.',
           'Реальное качество не определяется числом ID. Разметки истинных личностей нет.','']
    for name,stats,*_ in runs:
        lines.append(name+': '+ '; '.join(f'{k}={v}' for k,v in stats.items()))
    lines.append('\nИзменение объединённых пар относительно 4.9 (только общие распознанные наблюдения):')
    for name,_,labels,*_ in runs[1:]:
        common,both,split,joined=pair_agreement(runs[0][2],labels)
        lines.append(f'{name}: общих={common}; вместе в обоих={both}; разъединено пар={split}; объединено новых пар={joined}')
    lines.extend(['\nПодробный журнал:',*logs])
    (out/'report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8-sig')
    return out
