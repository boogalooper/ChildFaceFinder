"""Constrained average-link; fixed variant shared by the working and comparison modes."""
from collections import Counter
import numpy as np

MAX_ANCHORS = 3000


def average_groups(groups, threshold, strict, margin, cancel, log, *, adaptive=False, allow_saved=False):
    n = len(groups)
    if n > MAX_ANCHORS:
        raise ValueError(f'Экспериментальный алгоритм: максимум {MAX_ANCHORS} опорных наблюдений, получено {n}.')
    if not n:
        return []
    if not allow_saved and any(g['name'] is not None or len(g['vectors']) != 1 for g in groups):
        raise ValueError('Ожидаются новые одиночные наблюдения без сохранённых ID')
    lengths = [len(g['vectors']) for g in groups]
    if sum(lengths) > MAX_ANCHORS:
        raise ValueError(f'Average-link: слишком большая компонента ({sum(lengths)} образцов)')
    vectors = np.stack([v for g in groups for v in g['vectors']]).astype(np.float32)
    raw = np.clip(1 - vectors @ vectors.T, 0, 2)
    bounds = np.cumsum([0]+lengths)
    vector_members = [list(range(bounds[i], bounds[i+1])) for i in range(n)]
    if all(k == 1 for k in lengths):
        means = raw.copy()
    else:
        means = np.add.reduceat(np.add.reduceat(raw, bounds[:-1], axis=0), bounds[:-1], axis=1)
        means /= np.asarray(lengths, dtype=np.float32)[:, None] * np.asarray(lengths, dtype=np.float32)[None, :]
    scores = means.copy()
    conflicts = np.zeros((n, n), dtype=bool)
    by_photo = {}
    for i, g in enumerate(groups):
        for p in g['photos']:
            by_photo.setdefault(p, []).append(i)
    for ids in by_photo.values():
        conflicts[np.ix_(ids, ids)] = True
    named = [i for i,g in enumerate(groups) if g['name'] is not None]
    if named:
        conflicts[np.ix_(named,named)] = True
    np.fill_diagonal(conflicts, True)
    active = np.ones(n, dtype=bool)
    counts = np.asarray(lengths, dtype=np.int64)
    dispersion = np.zeros(n, dtype=np.float32)
    members = [[i] for i in range(n)]
    if adaptive:
        for i,k in enumerate(lengths):
            if k>1:
                dispersion[i] = raw[np.ix_(vector_members[i],vector_members[i])].sum()/(k*(k-1))
    base = max(strict, threshold - max(margin, .04))
    outer = min(2., threshold * 1.5)
    # The adaptive variant extends the average-distance allowance only for
    # groups with measured internal diversity, never beyond the match threshold.
    def limits(i):
        if adaptive:
            limit = base + (threshold-base) * np.clip(np.maximum(dispersion[i], dispersion) / max(strict, .02), 0, 1)
        else:
            limit = np.full(n, base, dtype=np.float32)
        return np.where((counts[i] == 1) & (counts == 1), strict, limit)

    def refresh(i):
        row = means[i].copy()
        row[~active | conflicts[i] | (row > limits(i)+1e-6)] = np.inf
        scores[i, :] = row
        scores[:, i] = row

    for i in range(n):
        cancel()
        refresh(i)
    rejects = Counter()
    merged = 0
    while True:
        cancel()
        idx = int(scores.argmin())
        a, b = divmod(idx, n)
        score = float(scores[a, b])
        if not np.isfinite(score):
            break
        if a > b:
            a, b = b, a
        na, nb = int(counts[a]), int(counts[b])
        d = raw[np.ix_(vector_members[a], vector_members[b])]
        # Competition is relevant only when the alternative is a known
        # different person (co-occurrence with the proposed partner).
        ca = active & ~conflicts[a] & conflicts[b]
        cb = active & ~conflicts[b] & conflicts[a]
        ca[[a,b]] = cb[[a,b]] = False
        reason = None
        if (np.any(means[a,ca] < score + margin-1e-6)
                or np.any(means[b,cb] < score + margin-1e-6)):
            reason = 'конкурирующая группа'
        elif d.max() > outer+1e-6:
            reason = 'внешняя граница'
        elif min(np.mean(d.min(axis=0) <= threshold+1e-6),
                 np.mean(d.min(axis=1) <= threshold+1e-6)) < .8:
            reason = 'взаимное покрытие'
        elif min(na,nb)==1 and max(na,nb)>1 and ((d<=threshold+1e-6).sum()<2 or d.min()>strict+.06+1e-6):
            reason = 'одиночное наблюдение без поддержки'
        elif min(na,nb)>1 and (np.sum(d.min(axis=0)<=threshold+1e-6)<2 or np.sum(d.min(axis=1)<=threshold+1e-6)<2):
            reason = 'мало независимых образцов'
        if reason:
            rejects[reason] += 1
            scores[a,b] = scores[b,a] = np.inf
            continue
        # Exact Lance-Williams update for average-link; never average already
        # normalized cluster centers, which would overweight small clusters.
        new_mean = (na*means[a]+nb*means[b])/(na+nb)
        new_disp = (na*(na-1)*dispersion[a]+nb*(nb-1)*dispersion[b]+2*na*nb*score)/((na+nb)*(na+nb-1))
        means[a,:] = means[:,a] = new_mean
        means[a,a] = 0
        counts[a] += counts[b]
        dispersion[a] = new_disp
        conflicts[a,:] = conflicts[:,a] = conflicts[a] | conflicts[b]
        conflicts[a,a] = True
        active[b] = False
        scores[b,:] = scores[:,b] = np.inf
        members[a].extend(members[b]); members[b] = []
        vector_members[a].extend(vector_members[b]); vector_members[b] = []
        refresh(a)
        merged += 1
        if merged % 100 == 0:
            log(f'Average-link: объединено {merged}; осталось {n-merged}')
    result = []
    for i in np.flatnonzero(active):
        indices = members[i]
        group = dict(name=next((groups[j]['name'] for j in indices if groups[j]['name'] is not None), None),
                     vectors=[v for j in indices for v in groups[j]['vectors']],
                     photos=set().union(*(groups[j]['photos'] for j in indices)),
                     members=[k for j in indices for k in groups[j]['members']], robust=True)
        result.append(group)
    log(f'Average-link: начальных наблюдений={n}; объединено={merged}; групп={len(result)}; '
        f'адаптивный={adaptive}; базовый порог={base:.3f}; внешний предел={outer:.3f}; '
        + '; '.join(f'{k}={v}' for k,v in sorted(rejects.items())))
    return result


def production_groups(groups, threshold, strict, margin, cancel, log):
    """Partition large problems only where average-link cannot interact.

    Cross-component initial mean distances exceed threshold. Every subsequent
    mean is a weighted average, so neither a merge nor a competing mean can
    cross the boundary. If a single component exceeds the bounded matrix size,
    use the existing conservative 4.9 path rather than silently dropping faces.
    """
    if sum(len(g['vectors']) for g in groups) <= MAX_ANCHORS:
        return average_groups(groups, threshold, strict, margin, cancel, log, allow_saved=True)
    n = len(groups)
    means = np.stack([np.mean(g['vectors'], axis=0) for g in groups]).astype(np.float32)
    parents = list(range(n))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    # Include the epsilon used by the merge/competition tests and a small
    # allowance for roundoff in the centroid-based partition calculation.
    limit = max(threshold, max(strict, threshold - max(margin, .04)) + margin) + 1e-5
    for start in range(0,n,128):
        cancel()
        dist = 1 - means[start:start+128] @ means.T
        for offset,row in enumerate(dist):
            i = start+offset
            for j in np.flatnonzero(row[i+1:] <= limit) + i+1:
                a,b = root(i),root(int(j))
                if a != b:
                    parents[b] = a
    components = {}
    for i,g in enumerate(groups):
        components.setdefault(root(i), []).append(g)
    largest = max(sum(len(g['vectors']) for g in gs) for gs in components.values())
    log(f'Average-link: независимых компонент={len(components)}; наибольшая={largest} образцов')
    if largest > MAX_ANCHORS:
        log('Average-link: большая связная компонента; безопасный резервный алгоритм 4.9 для всей съёмки.')
        return None
    result = []
    for gs in components.values():
        cancel()
        result.extend(average_groups(gs, threshold, strict, margin, cancel, log, allow_saved=True))
    return result
