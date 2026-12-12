"""Constrained face grouping with conservative identity refinement."""
import json
import re
from pathlib import Path
from itertools import groupby
from identity_refinement import merge_fragments, resolve_photo, refine_neighbours, distances as gallery_distances
from robust_clustering import merge_robust, core_vectors

import numpy as np
from runtime_safety import atomic_path, file_snapshot


def recognition_issues(face, *, anchor=False, min_face_px=45, blur_threshold=45):
    """Identity reliability, intentionally independent of eyes/composition filters."""
    issues = []
    try:
        box = np.asarray(face.bbox, dtype=np.float64)
        if box.shape != (4,) or not np.isfinite(box).all():
            return ['некорректные координаты лица']
        x1, y1, x2, y2 = box
        score = float(face.det_score)
    except (TypeError, ValueError):
        return ['некорректные данные детекции']
    size = min(x2 - x1, y2 - y1)
    if size < (max(60, min_face_px) if anchor else max(24, min_face_px * .5)):
        issues.append('недостаточный размер лица для распознавания')
    if not np.isfinite(score) or not 0 <= score <= 1 or score < (.6 if anchor else .25):
        issues.append('низкая уверенность детектора')
    if getattr(face, 'analysis_skipped', False):
        return issues or ['нейросетевой анализ не выполнялся']
    blur = getattr(face, 'blur_score', None)
    if blur is not None and (not np.isfinite(blur) or blur < (max(30, blur_threshold) if anchor else max(10, blur_threshold * .25))):
        issues.append('недостаточная резкость для распознавания')
    pose = getattr(face, 'pose', None)
    if pose is not None:
        pose = np.asarray(pose)
        if pose.shape != (3,):
            return issues + ['некорректный ракурс лица']
        pitch, yaw, roll = pose
        limits = (35, 45, 45) if anchor else (65, 80, 85)
        if not np.isfinite(pose).all() or any(abs(v) > limit for v, limit in zip(pose, limits)):
            issues.append('слишком сложный ракурс для распознавания')
    if anchor and getattr(face, 'source', '').startswith('rescue-'):
        issues.append('восстановленная детекция не используется как образец')
    vector = np.asarray(face.embedding, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all() or not np.isfinite(norm) or norm < 1e-8:
        issues.append('некорректный embedding')
    return issues


def _gallery(vectors, limit=8, min_distance=1e-6):
    """Deterministic farthest-point sampling retains different confident views."""
    matrix = np.stack(vectors)
    selected = [0]
    distances = 1 - matrix @ matrix[0]
    while len(selected) < min(limit, len(matrix)):
        distances[selected] = -1
        index = int(np.argmax(distances))
        if distances[index] < min_distance:
            break
        selected.append(index)
        distances = np.minimum(distances, 1 - matrix @ matrix[index])
    return matrix[selected]


def assign_identities(analyses, folder, threshold, margin, cancel, *, details=None,
                      min_face_px=45, blur_threshold=45, log=None, galleries_out=None,
                      max_gap_seconds=12., max_filename_gap=5, contextual=False, retry=None,
                      dry_run=False, group_builder=None, refine_series=True,
                      production_average=False, status_out=None, status_reasons_out=None,
                      ignored_out=None, reject_blur=True):
    """Group reliable faces globally, then match weaker faces to frozen galleries.

    details holds the same match tuples as the reference matcher. Unresolved
    faces are omitted from assignments and never create permanent identities.
    """
    if not np.isfinite([threshold, margin, min_face_px, blur_threshold]).all() or not 0 < threshold <= 1 or not 0 <= margin <= 1 or min_face_px <= 0 or blur_threshold < 0:
        raise ValueError('Некорректные параметры группировки')
    details = details if details is not None else {}
    log = log or (lambda text: None)
    path = Path(folder) / 'ChildFaceFinder_people.json'
    cancel()
    records = []
    if group_builder is not None and not dry_run:
        raise ValueError("Экспериментальная группировка разрешена только в режиме сравнения")
    before = None if dry_run else file_snapshot(path)
    if before is not None:
        data = json.loads(before.decode('utf-8-sig'))
        if not isinstance(data, dict) or data.get('version') not in (1, 2):
            raise ValueError('Неизвестная версия каталога ID')
        records = data.get('people')
        if not isinstance(records, list):
            raise ValueError('Повреждён каталог ID: people должен быть списком')
    entries = []
    for analysis in sorted(analyses, key=lambda a: (str(a.path).casefold(), str(a.path))):
        for face in sorted(analysis.faces, key=lambda f: (f.bbox, -f.det_score)):
            entries.append((analysis.path, face))
    groups = []
    names_seen = set()
    dimension = None
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get('id'), str) or not record['id'].strip():
            raise ValueError('Повреждён каталог ID: отсутствует имя')
        name = re.sub(r'^Ребёнок_(\d+)$', r'Лицо_\1', record['id'])
        if name.casefold() in {n.casefold() for n in names_seen}:
            raise ValueError('Повторяющиеся ID в каталоге')
        names_seen.add(name)
        vectors = np.asarray(record.get('embeddings', [record.get('embedding')]), dtype=np.float64)
        if (vectors.ndim != 2 or not 1 <= len(vectors) <= 8 or not np.isfinite(vectors).all()
                or np.any(abs(np.linalg.norm(vectors, axis=1) - 1) > .01)):
            raise ValueError('Повреждён embedding в каталоге ID')
        if dimension is not None and dimension != vectors.shape[1]:
            raise ValueError('Несовместимые размеры embeddings каталога')
        dimension = vectors.shape[1]
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        groups.append(dict(name=name, vectors=list(vectors.astype(np.float32)), photos=set(), members=[]))
    options = dict(min_face_px=min_face_px, blur_threshold=blur_threshold)
    for index, (photo, face) in enumerate(entries):
        cancel()
        if recognition_issues(face, anchor=True, **options):
            continue
        vector = np.asarray(face.embedding, dtype=np.float64)
        vector = (vector / np.linalg.norm(vector)).astype(np.float32)
        if dimension is not None and dimension != len(vector):
            raise ValueError('Каталог ID создан другой моделью: размер embeddings отличается')
        dimension = len(vector)
        groups.append(dict(name=None, vectors=[vector], photos={photo}, members=[index]))
    # Build bounded nearest-neighbour edges in blocks; never allocate an N x N matrix.
    parents = list(range(len(groups)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    strict = min(.32, max(.02, threshold - max(.04, margin)))
    log(f'Группировка: надёжных лиц {sum(len(g["members"]) for g in groups)}; строгий порог {strict:.3f}')
    edges = []
    deferred = set()
    if groups:
        owners = np.array([i for i, g in enumerate(groups) for _ in g['vectors']])
        matrix = np.stack([v for g in groups for v in g['vectors']])
        # At this stage every unsaved group is a single anchor from one photo.
        # Co-occurring faces cannot be its identity, so do not spend its 16
        # neighbour slots on them or defer an anchor because of its own photo.
        # Faces from other photos still see all those competing observations.
        photo_indices = {}
        for index, owner in enumerate(owners):
            for photo in groups[int(owner)]['photos']:
                photo_indices.setdefault(photo, []).append(index)
        for start in range(0, len(matrix), 128):
            cancel()
            distances = 1 - matrix[start:start + 128] @ matrix.T
            for offset, row in enumerate(distances):
                i = start + offset
                owner = int(owners[i])
                row[owners == owner] = np.inf
                for photo in groups[owner]['photos']:
                    row[photo_indices[photo]] = np.inf
                k = min(16, len(row))
                candidates = np.argpartition(row, k - 1)[:k]
                # If equally plausible neighbours are different faces from the
                # same photograph, do not use this face to join either group.
                nearest = float(np.min(row[candidates]))
                close = [int(owners[j]) for j in candidates
                         if row[j] <= strict and row[j] - nearest < max(margin, 1e-6)]
                if groups[int(owners[i])]['name'] is None:
                    if len({groups[o]['name'] for o in close if groups[o]['name'] is not None}) > 1:
                        deferred.add(int(owners[i]))
                    competing_photos = set()
                    for owner in sorted(set(close)):
                        photos = groups[owner]['photos']
                        if photos & competing_photos:
                            deferred.add(int(owners[i]))
                            break
                        competing_photos.update(photos)
                for j in candidates:
                    if row[j] <= strict:
                        a, b = sorted((int(owners[i]), int(owners[j])))
                        edges.append((float(row[j]), a, b))
            if start % 1024 == 0:
                log(f'Группировка: сравнение образцов {min(start + 128, len(matrix))}/{len(matrix)}')
    built = None
    if group_builder is not None:
        built = group_builder([g for i, g in enumerate(groups) if i not in deferred],
                              threshold, strict, margin, cancel, log)
    elif production_average:
        from experimental_clustering import production_groups
        built = production_groups([g for i, g in enumerate(groups) if i not in deferred],
                                  threshold, strict, margin, cancel, log)
    if built is not None:
        groups = built
        # Context refinement expects galleries, even in the Average-link path.
        for group in groups:
            group['gallery'] = _gallery(group['vectors'])
    else:
        # Complete-link prevents a chain of lookalikes gradually joining two people.
        for distance, a, b in sorted(set(edges)):
            cancel()
            if a in deferred or b in deferred:
                continue
            a, b = root(a), root(b)
            if a == b:
                continue
            ga, gb = groups[a], groups[b]
            if ga['photos'] & gb['photos'] or (ga['name'] and gb['name']):
                continue
            va, vb = np.stack(ga['vectors']), np.stack(gb['vectors'])
            compatible = True
            for start in range(0, len(va), 128):
                cancel()
                if np.any(1 - va[start:start + 128] @ vb.T > strict + 1e-6):
                    compatible = False
                    break
            if not compatible:
                continue
            parents[b] = a
            ga['name'] = ga['name'] or gb['name']
            ga['vectors'].extend(gb['vectors'])
            ga['photos'].update(gb['photos'])
            ga['members'].extend(gb['members'])
            gb['vectors'] = []
            gb['photos'] = set()
            gb['members'] = []
        groups = [g for i, g in enumerate(groups) if root(i) == i and i not in deferred]
        for group in groups:
            group['gallery'] = _gallery(group['vectors'])
        log(f'Группировка: начальных групп={len(groups)}; отложено неоднозначных опор={len(deferred)}')
        groups = merge_fragments(groups, threshold, strict, margin, cancel, log, gallery_builder=_gallery)
        groups = merge_robust(groups, threshold, strict, margin, cancel, log, gallery_builder=_gallery)
    robust_members = {i for g in groups if g.get('robust') for i in g['members']}
    if contextual:
        from discovery_context import merge_context_groups
        groups = merge_context_groups(groups, entries, analyses, threshold, margin, cancel, log,
                    gallery_builder=_gallery, max_gap_seconds=max_gap_seconds, max_filename_gap=max_filename_gap)
    saved_names = names_seen.copy()
    number = max([int(n.split('_')[1]) for n in names_seen if re.fullmatch(r'Лицо_\d+', n)] or [0]) + 1
    for group in groups:
        if group['name'] is None:
            while f'Лицо_{number:04d}' in names_seen:
                number += 1
            group['name'] = f'Лицо_{number:04d}'
            names_seen.add(group['name'])
            number += 1
        group['gallery'] = _gallery(core_vectors(group['vectors'], strict) if robust_members.intersection(group['members']) else group['vectors'])
    names = [g['name'] for g in groups]
    # Count distinct current ORIGINAL anchor photographs, not saved vectors,
    # weak assignments or restored observations. A rerun cannot inflate support.
    statuses = {g['name']: ('confirmed' if len(g['photos']) >= 3 else
                            'rare' if len(g['photos']) == 2 else 'unconfirmed') for g in groups}
    status_reasons = {}
    if production_average and status_out is not None:
        from identity_confirmation import audit_groups
        statuses, status_reasons = audit_groups(groups, entries, threshold, margin, cancel, log)
    if status_out is not None:
        status_out.update(statuses)
    if status_reasons_out is not None:
        status_reasons_out.update(status_reasons)
    assignments = {}
    used = {}
    for group in groups:
        for index in group['members']:
            photo, face = entries[index]
            assignments[id(face)] = group['name']
            details[id(face)] = (group['name'], group['name'], 0., None, None, None)
            used.setdefault(photo, set()).add(group['name'])
    # Freeze samples here: second-pass matches never become new anchors.
    anchor_ids = frozenset(assignments)
    # Process one photograph at a time: do not retain all face/person scores.
    for photo, photo_entries in groupby(entries, key=lambda row: row[0]):
        rows = []
        for _, face in photo_entries:
            cancel()
            if id(face) in assignments:
                continue
            issues = recognition_issues(face, **options)
            if issues or not groups:
                details[id(face)] = (None, '', float('inf'), None, None,
                                     '; '.join(issues) if issues else 'нет надёжных образцов')
                continue
            vector = np.asarray(face.embedding, dtype=np.float64)
            vector = (vector / np.linalg.norm(vector)).astype(np.float32)
            if len(vector) != dimension:
                raise ValueError('Несовместимый размер embedding лица')
            samples = [gallery_distances(g['gallery'], vector) for g in groups]
            scores = [float(d.min()) for d in samples]
            order = np.argsort(scores, kind='stable')
            best = int(order[0])
            second = int(order[1]) if len(order) > 1 else None
            dist = scores[best]
            second_dist = scores[second] if second is not None else None
            problem = None
            if dist > threshold:
                problem = 'дистанция выше порога; отдельный ID не создан без надёжного образца'
            elif second_dist is not None and second_dist - dist < max(margin, 1e-6):
                problem = 'слишком близкая вторая цель'
            info = (None, names[best], dist, names[second] if second is not None else None, second_dist, problem)
            details[id(face)] = info
            if dist <= threshold:
                rows.append((face, samples, info))
        cancel()
        for face, info in resolve_photo(rows, names, threshold, margin, used.get(photo, set()), cancel):
            details[id(face)] = info
            if info[0] is not None:
                assignments[id(face)] = info[0]
    if refine_series:
        refine_neighbours(analyses, details, names, [g['gallery'] for g in groups],
                          threshold, margin, lambda f, **kw: not recognition_issues(f, **options, **kw),
                          cancel, log, max_gap_seconds=max_gap_seconds, anchor_ids=anchor_ids,
                          discovery_context=True, max_filename_gap=max_filename_gap)
    if retry is not None:
        retry(analyses, details, names, [g['gallery'] for g in groups], anchor_ids)
    if production_average and status_out is not None:
        # The global assignment and contextual passes may propose a weak
        # observation despite a close biometric competitor. Do not select it
        # just because the other candidate was occupied. Confirmed groups
        # additionally need two distinct ORIGINAL support photographs.
        original_support = {}
        for g in groups:
            pairs = [(entries[i][0], np.asarray(entries[i][1].embedding, dtype=np.float32))
                     for i in g['members']]
            if pairs:
                matrix = np.stack([v / np.linalg.norm(v) for _,v in pairs])
                original_support[g['name']] = ([photo for photo,_ in pairs], matrix)
        rejected = 0
        for photo, face in entries:
            cancel()
            info = details[id(face)]
            name = info[0]
            if name is None or id(face) in anchor_ids:
                continue
            issue = recognition_issues(face, **options)
            if not issue:
                vector = np.asarray(face.embedding, dtype=np.float32)
                vector = vector / np.linalg.norm(vector)
                scores = sorted((float(gallery_distances(g['gallery'], vector).min()), g['name']) for g in groups)
                if (scores[0][1] != name or scores[0][0] > threshold+1e-6 or
                        (len(scores)>1 and scores[1][0]-scores[0][0] < max(margin, 1e-6))):
                    issue = ['нет однозначного подтверждения галереей']
                elif name in original_support and len(set(original_support[name][0])) >= 3:
                    # Demoting a group must not relax its weak-assignment checks.
                    photos, matrix = original_support[name]
                    support = {p for p,d in zip(photos, gallery_distances(matrix, vector))
                               if p != photo and d <= threshold+1e-6}
                    if len(support) < 2:
                        issue = ['мало исходных опорных кадров для подтверждённого ID']
            if issue:
                details[id(face)] = (None, *info[1:5], '; '.join(issue))
                rejected += 1
        log(f'Финальная проверка слабых назначений: исключено={rejected}')
        ignored = set()
        recover_residuals(entries, groups, statuses, original_support, details,
                          threshold, margin, options, cancel, log, ignored, reject_blur)
        if ignored_out is not None:
            ignored_out.update(ignored)
        remaining = {info[0] for info in details.values()}
        retired = set()
        for g in groups:
            name = g['name']
            if statuses[name] == 'confirmed':
                continue
            members = [i for i in g['members'] if details[id(entries[i][1])][0] == name]
            if len(members) == len(g['members']):
                continue
            g['members'] = members
            g['photos'] = {entries[i][0] for i in members}
            if members:
                vectors = np.stack([entries[i][1].embedding for i in members])
                g['gallery'] = _gallery(vectors / np.linalg.norm(vectors, axis=1, keepdims=True))
            if name not in remaining and name not in saved_names:
                retired.add(name)
            elif len(members) < 3:
                statuses[name] = status_out[name] = 'rare' if len(members) == 2 else 'unconfirmed'
                status_reasons[name] = f'Осталось исходных опор: {len(members)}'
                if status_reasons_out is not None:
                    status_reasons_out[name] = status_reasons[name]
        if retired:
            groups = [g for g in groups if g['name'] not in retired]
            names = [g['name'] for g in groups]
            for name in retired:
                status_out.pop(name, None)
                if status_reasons_out is not None:
                    status_reasons_out.pop(name, None)
    assignments = {id(face): details[id(face)][0] for _, face in entries
                   if details[id(face)][0] is not None}
    # Flag separate but similar groups for review, without forcing a merge.
    warnings = {}
    for a, ga in enumerate(groups):
        cancel()
        for gb in groups[a + 1:]:
            if ga['photos'] & gb['photos']:
                continue
            distance = float(np.min(1 - ga['gallery'] @ gb['gallery'].T))
            if distance <= threshold:
                warnings.setdefault(ga['name'], []).append(gb['name'])
                warnings.setdefault(gb['name'], []).append(ga['name'])
    for _photo, face in entries:
        name = assignments.get(id(face))
        if name in warnings:
            old = details[id(face)]
            details[id(face)] = (*old[:5], 'похожие отдельные группы: ' + ', '.join(warnings[name]))
    cancel()
    payload = {'version': 2, 'people': [
        dict({'id': g['name'], 'embeddings': g['gallery'].tolist()},
             **({'status': statuses[g['name']], 'anchor_photos': len(g['photos']),
                 'status_reason': status_reasons.get(g['name'], '')}
                if production_average else {})) for g in groups
    ]}
    if not dry_run:
        with atomic_path(path, expected=before, cancel=cancel) as temp:
            temp.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    observed = {}
    for photo, face in entries:
        name = assignments.get(id(face))
        if name is not None:
            observed.setdefault(name, set()).add(photo)
    log(f'Группировка: людей в текущей папке {len(observed)}; '
        f'лиц определено {len(assignments)}/{len(entries)}')
    log(f'Группировка — диагностика: ID в одном кадре={sum(len(p)==1 for p in observed.values())}; '
        f'ID с похожими отдельными группами={sum(n in warnings for n in observed)}; '
        f'определено с предупреждением={sum(n in warnings for n in assignments.values())}; '
        f'не определено={len(entries)-len(assignments)}')
    if status_out is not None:
        log('Статус ID (по исходным опорным кадрам и согласованности): ' + '; '.join(
            f'{title}={sum(statuses[n]==key for n in observed)}' for key,title in
            [('confirmed','подтверждено'),('rare','редкие'),('unconfirmed','не подтверждено')]))
    if galleries_out is not None:
        galleries_out.update({g['name']: g['gallery'] for g in groups})
    return names, [g['gallery'][0] for g in groups], assignments


def unique_photo_matches(rows, margin):
    """At most one face per identity; close competitors remain unresolved."""
    result = list(rows)
    candidates = {}
    for index, (_face, info) in enumerate(rows):
        if info[0] is not None:
            candidates.setdefault(info[0], []).append((info[2], index))
    for values in candidates.values():
        if len(values) < 2:
            continue
        values.sort()
        winner = values[0][1] if values[1][0] - values[0][0] >= max(margin, 1e-6) else None
        for _distance, index in values:
            if index == winner:
                continue
            face, info = result[index]
            result[index] = (face, (None, *info[1:5], 'два лица одного кадра претендуют на одного человека'))
    return result

def resolve_reference_conflicts(rows, references, threshold, margin):
    """Reconsider competing reference matches as one assignment per photo."""
    from scipy.optimize import linear_sum_assignment

    eligible = [(i, f, info) for i, (f, info) in enumerate(rows)
                if info[0] is not None or info[5] in (
                    'слишком близкая вторая цель',
                    'два лица одного кадра претендуют на одного человека')]
    if len(eligible) < 2:
        return rows
    best_ids = [info[1] for _, _, info in eligible]
    if len(set(best_ids)) == len(best_ids) and all(info[0] is not None for _, _, info in eligible):
        return rows
    names = references.person_ids
    dist = np.full((len(eligible), len(names)), np.inf)
    for k, (_, face, info) in enumerate(eligible):
        v = face.embedding
        d = np.clip(1 - references.matrix @ (v / max(float(np.linalg.norm(v)), 1e-12)), 0, 2)
        np.minimum.at(dist[k], references.ref_person_indices, d)
        # Retain independently validated second-pass evidence for this face only.
        if info[0] is not None:
            col = names.index(info[0])
            dist[k, col] = min(dist[k, col], info[2])
    gain = np.maximum(0, threshold - dist)
    weights = np.pad(gain, ((0, 0), (0, len(eligible))))
    r, c = linear_sum_assignment(weights, maximize=True)
    total = weights[r, c].sum()
    result = list(rows)
    for k, col in zip(r, c):
        idx, face, info = eligible[k]
        resolved = col < len(names) and weights[k, col] > 0
        contested = resolved and (np.count_nonzero(gain[k]) > 1 or np.count_nonzero(gain[:, col]) > 1)
        if contested:
            saved = weights[k, col]
            weights[k, col] = -1
            ar, ac = linear_sum_assignment(weights, maximize=True)
            resolved = total - weights[ar, ac].sum() >= max(1e-6, margin)
            weights[k, col] = saved
        if resolved:
            alternate = min((j for j in range(len(names)) if j != col),
                            key=lambda j: dist[k, j], default=None)
            result[idx] = face, (names[col], names[col], float(dist[k,col]),
                                 names[alternate] if alternate is not None else None,
                                 float(dist[k,alternate]) if alternate is not None else None, None)
        else:
            result[idx] = face, (None, *info[1:5], 'неоднозначное назначение лиц кадра')
    return result


def _cluster_score(matrix, vector):
    """Use up to three distinct views, starting with the closest original."""
    distances = gallery_distances(matrix, vector)
    chosen = []
    for idx in np.argsort(distances, kind='stable'):
        if chosen and np.any(matrix[chosen] @ matrix[idx] > .99):
            continue
        chosen.append(idx)
        if len(chosen) == 3:
            break
    return float(np.median(distances[chosen])), len(chosen)


def recover_residuals(entries, groups, statuses, support, details, threshold, margin,
                      options, cancel, log, ignored, reject_blur):
    from collections import Counter, defaultdict

    matrices = {g['name']: support[g['name']][1] if g['name'] in support else g['gallery']
                for g in groups}
    occupied = defaultdict(set)
    for photo, face in entries:
        occupied[photo].add(details[id(face)][0])
    proposals = []
    claims = Counter()
    for photo, face in entries:
        cancel()
        source = details[id(face)][0]
        if statuses.get(source) == 'confirmed':
            continue
        blur = getattr(face, 'blur_score', None)
        reasons = getattr(face, 'quality_reasons', ()) or ()
        clipped = any('фактически обрезан' in reason for reason in reasons)
        if clipped or (reject_blur and blur is not None and blur < options['blur_threshold'] * .5):
            ignored.add(id(face))
            info = details[id(face)]
            details[id(face)] = (None, *info[1:5], 'явно обрезанное или сильно нерезкое лицо')
            continue
        if recognition_issues(face, **options):
            continue
        vector = np.asarray(face.embedding, dtype=np.float32)
        vector = vector / np.linalg.norm(vector)
        scores = []
        for name, matrix in matrices.items():
            if name != source:
                score, count = _cluster_score(matrix, vector)
                scores.append((score, name, count))
        if not scores:
            continue
        scores.sort()
        score, winner, count = scores[0]
        runner, rival = scores[1][:2] if len(scores) > 1 else (None, None)
        if (statuses[winner] != 'confirmed' or count < 3 or winner in occupied[photo]
                or score > threshold or (runner is not None and runner-score < max(margin, 1e-6))):
            continue
        proposals.append((photo, face, source, (winner, winner, score, rival, runner, None)))
        claims[photo, winner] += 1
    suggested = 0
    for photo, face, source, info in proposals:
        cancel()
        winner, _, score, rival, runner, _ = info
        if claims[photo, winner] == 1:
            suggested += 1
            competitor = f'{rival} ({runner:.4f})' if rival else 'нет'
            log(f'{photo} {face.bbox}: {source or "без ID"}, кандидат для проверки {winner} ({score:.4f}), конкурент {competitor}')
    log(f'Сопоставление по нескольким исходным опорам: предложено для проверки={suggested}; '
        f'пропущено по качеству={len(ignored)}')
