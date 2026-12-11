"""Independent confirmation audit of existing discovery groups.

Only current original anchor observations provide evidence. The audit never
moves a face, merges groups, or alters recognition thresholds or cache data.
"""
from collections import Counter

import numpy as np


_BLOCK = 128
_EPS = 1e-6


def audit_groups(groups, entries, threshold, margin, cancel, log):
    """Return status and explanation per ID, with bounded pairwise workspaces."""
    samples = {}
    for group in groups:
        cancel()
        rows = [entries[i] for i in group['members']]
        photos = [p for p, _ in rows]
        if rows:
            matrix = np.stack([np.asarray(f.embedding, dtype=np.float32) for _, f in rows])
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        else:
            matrix = None
        samples[group['name']] = (photos, matrix, rows)

    statuses, reasons = {}, {}
    counts = Counter()
    for name, (photos, matrix, rows) in samples.items():
        cancel()
        n = len(set(photos))
        if n < 3:
            statuses[name] = 'rare' if n == 2 else 'unconfirmed'
            reasons[name] = 'два исходных опорных кадра' if n == 2 else 'менее двух исходных опорных кадров'
            continue
        issues = []
        if len(photos) != n:
            # This should already be impossible under the grouping constraint.
            issues.append('повтор опорного кадра внутри группы')
            statuses[name] = 'unconfirmed'
            reasons[name] = '; '.join(issues)
            counts.update(issues)
            log(f'Проверка ID {name}: опор={n}; статус=не подтверждено; {reasons[name]}')
            continue
        own = np.empty(n, dtype=np.float32)
        sums = np.empty(n, dtype=np.float64)
        unsupported = 0
        for start in range(0, n, _BLOCK):
            cancel()
            stop = min(start + _BLOCK, n)
            d = np.clip(1 - matrix[start:stop] @ matrix.T, 0, 2)
            idx = np.arange(stop-start)
            d[idx, start+idx] = 0
            sums[start:stop] = d.sum(axis=1, dtype=np.float64)
            d[idx, start+idx] = np.inf
            two = np.partition(d, 1, axis=1)[:, :2]
            own[start:stop] = two.mean(axis=1)
            unsupported += int(np.sum(two.max(axis=1) > threshold+_EPS))
        medoid = int(np.argmin(sums))
        center_dist = np.clip(1 - matrix @ matrix[medoid], 0, 2)
        coverage = float(np.mean(center_dist <= threshold+_EPS))
        median = float(np.median(np.delete(center_dist, medoid)))
        if unsupported:
            issues.append('не все опоры подтверждены двумя другими кадрами')
        if coverage < .8-_EPS or median > max(0., threshold-max(margin,.04))+_EPS:
            issues.append('недостаточная согласованность ядра группы')

        # Compare leave-one-out two-photo support to two distinct current
        # photos of each rival. A rival already represented in this frame
        # cannot be this face, so never use it as competing evidence there.
        # A single isolated, merely comparable pair is diagnostic only;
        # repeated comparable evidence or a clearly better rival is unsafe.
        rivals = []
        comparable_total = 0
        for rival, (other_photos, other, _) in samples.items():
            cancel()
            if rival == name or len(other_photos) < 2 or len(set(other_photos)) != len(other_photos):
                continue
            other_set = set(other_photos)
            comparable = strong = 0
            for start in range(0, n, _BLOCK):
                cancel()
                stop = min(start+_BLOCK, n)
                eligible = np.asarray([p not in other_set for p in photos[start:stop]])
                if not eligible.any():
                    continue
                d = np.clip(1 - matrix[start:stop][eligible] @ other.T, 0, 2)
                two = np.partition(d, 1, axis=1)[:, :2]
                supported = two.max(axis=1) <= threshold+_EPS
                score = two.mean(axis=1)
                local = own[start:stop][eligible]
                comparable += int(np.sum(supported & (score <= local+max(margin,_EPS)+_EPS)))
                strong += int(np.sum(supported & (score+max(margin,_EPS) < local-_EPS)))
            comparable_total += comparable
            if comparable >= 2 or strong:
                rivals.append(f'{rival} ({comparable}; лучше={strong})')
        if rivals:
            issues.append('конкурирующая группа')

        poses = []
        for _, face in rows:
            pose = getattr(face, 'pose', None)
            if pose is not None:
                a = np.asarray(pose, dtype=float)
                if a.shape == (3,) and np.isfinite(a).all():
                    poses.append(a)
        # Repeated frontal portraits are legitimate. Pose diversity is useful
        # diagnostic evidence, not an arbitrary minimum required for selection.
        pose_text = 'нет данных'
        if poses:
            spread = np.ptp(np.stack(poses), axis=0)
            pose_text = f'pitch={spread[0]:.1f}/yaw={spread[1]:.1f}/roll={spread[2]:.1f}°'
        statuses[name] = 'unconfirmed' if issues else 'confirmed'
        counts.update(issues)
        if issues:
            reasons[name] = '; '.join(issues) + (': '+', '.join(rivals) if rivals else '')
        log(f'Проверка ID {name}: опор={n}; без двойной поддержки={unsupported}; '
            f'покрытие ядра={coverage:.1%}; медиана до медоида={median:.4f}; '
            f'конкурирующих подтверждений={comparable_total}; разброс ракурсов={pose_text}; '
            f'статус={statuses[name]}' + (f'; причина={reasons[name]}' if issues else ''))
    demoted = sum(statuses[g['name']] == 'unconfirmed' and len(set(samples[g['name']][0])) >= 3 for g in groups)
    log(f'Проверка подтверждения ID: понижено={demoted}' +
        ''.join(f'; {k}={v}' for k,v in sorted(counts.items())))
    return statuses, reasons
