"""Constrained robust merging of newly discovered identity fragments.

Complete-link seeds stay unchanged. A second pass uses cross-gallery
coverage rather than demanding that every cross distance pass the normal
matching threshold. Nothing is joined on the strength of a single bridge.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class PairEvidence:
    score: float
    accepted: bool
    reason: str


def core_vectors(vectors, strict):
    """Medoid first; omit only a bounded, clearly peripheral tail from the
    representative gallery. Full observations remain available for validation.
    """
    matrix = np.stack(vectors)
    center = matrix.mean(axis=0)
    norm = float(np.linalg.norm(center))
    if norm < 1e-8:
        return matrix
    d = np.clip(1 - matrix @ (center / norm), 0, 2)
    order = np.argsort(d, kind='stable')
    limit = len(matrix) // 10
    keep = len(matrix)
    cutoff = max(strict, float(np.median(d)) + .08)
    while keep > len(matrix) - limit and d[order[keep-1]] > cutoff:
        keep -= 1
    return matrix[order[:keep]]


def _diverse(vectors, cancel):
    # Two distinct photographs alone can be almost identical duplicates.
    for start in range(0, len(vectors), 128):
        cancel()
        if np.any(vectors[start:start+128] @ vectors.T <= .96):
            return True
    return False


def pair_evidence(a, b, threshold, strict, margin, cancel, *, prepared=None):
    """Use all cross distances, in blocks, with bounded memory.

    At least half the cross distances must be within the strong threshold,
    at least 80% within the configured match threshold; every cross distance
    must fit a bounded outer envelope. Both sides need independent support.
    """
    if a['photos'] & b['photos']:
        return PairEvidence(math.inf, False, 'совместный кадр')
    if a['name'] and b['name']:
        return PairEvidence(math.inf, False, 'сохранённые ID')
    va, vb = prepared if prepared is not None else (np.stack(a['vectors']), np.stack(b['vectors']))
    na, nb = len(va), len(vb)
    near = min(threshold, max(strict, threshold - max(.02, margin)))
    outer = min(1., threshold + min(.12, threshold * .25))
    # The smaller of the two medians is not sufficient: both groups must
    # have a well-supported representative, not just one matching view.
    amin, bmin = np.full(na, np.inf), np.full(nb, np.inf)
    strong_rows, strong_cols = np.zeros(na, bool), np.zeros(nb, bool)
    inside = close = 0
    farthest = 0.
    for i in range(0, na, 128):
        cancel()
        for j in range(0, nb, 256):
            cancel()
            d = np.clip(1 - va[i:i+128] @ vb[j:j+256].T, 0, 2)
            ai, bj = slice(i,i+d.shape[0]), slice(j,j+d.shape[1])
            amin[ai] = np.minimum(amin[ai], d.min(axis=1))
            bmin[bj] = np.minimum(bmin[bj], d.min(axis=0))
            strong = d <= near + 1e-6
            strong_rows[ai] |= strong.any(axis=1)
            strong_cols[bj] |= strong.any(axis=0)
            close += int(strong.sum())
            inside += int((d <= threshold + 1e-6).sum())
            farthest = max(farthest, float(d.max()))
    if min(amin) > threshold + 1e-6:
        return PairEvidence(math.inf, False, 'далёкие группы')
    # Core distance for ranking (medoid + bounded tail removal). Exact
    # coverage and outer envelope below still include every observation.
    ca, cb = core_vectors(va, strict), core_vectors(vb, strict)
    # Use a bounded set of central and peripheral representative views for
    # ranking only. This avoids an additional full cross-distance matrix.
    ca = ca[np.linspace(0, len(ca)-1, min(32,len(ca)), dtype=int)]
    cb = cb[np.linspace(0, len(cb)-1, min(32,len(cb)), dtype=int)]
    median = float(np.median(np.clip(1 - ca @ cb.T, 0, 2)))
    score = .5 * (median + max(float(np.median(amin)), float(np.median(bmin))))
    def reject(reason):
        return PairEvidence(score, False, reason)
    if a['name'] or b['name']:
        return reject('сохранённый ID')
    if farthest > outer + 1e-6:
        return reject('далёкий выброс')
    if inside < math.ceil(.8 * na * nb) or close < math.ceil(.5 * na * nb):
        return reject('недостаточное межгрупповое согласие')
    if min(np.mean(amin <= near+1e-6), np.mean(bmin <= near+1e-6)) < .8:
        return reject('недостаточное взаимное покрытие')
    if min(na, nb) == 1:
        # Singletons cannot confirm each other. A lone face needs at least
        # two different confident views of the other group.
        views = vb[strong_cols] if na == 1 else va[strong_rows]
        if len(views) < 2 or not _diverse(views, cancel):
            return reject('мало независимых образцов')
    elif strong_rows.sum() < 2 or strong_cols.sum() < 2:
        return reject('мало независимых образцов')
    if min(amin) > min(threshold, strict + .06) + 1e-6:
        return reject('нет близкого опорного совпадения')
    return PairEvidence(score, True, '')


def _near_pairs(matrices, threshold, cancel):
    """Necessary angular-cap bound, not an approximate nearest-neighbour
    filter. A pair with any admissible distance cannot be screened out.
    Only 128 x number-of-groups temporary values are needed.
    """
    centers, radii = [], []
    for v in matrices:
        cancel()
        center = v.mean(axis=0, dtype=np.float64)
        norm = float(np.linalg.norm(center))
        if norm < 1e-8:
            center = np.asarray(v[0], dtype=np.float64)
            radius = np.pi
        else:
            center /= norm
            radius = np.arccos(np.clip(float(np.min(v @ center)), -1, 1))
        centers.append(center)
        radii.append(radius)
    if not centers:
        return
    centers, radii = np.stack(centers), np.asarray(radii)
    angle = np.arccos(np.clip(1-threshold-1e-6,-1,1))
    for start in range(0,len(centers),128):
        cancel()
        block = centers[start:start+128] @ centers.T
        allowed = np.cos(np.minimum(np.pi,radii[start:start+128,None]+radii[None,:]+angle+1e-5))
        for k,row in enumerate(block):
            i=start+k
            for j in np.flatnonzero(row[i+1:] >= allowed[k,i+1:] - 1e-7)+i+1:
                yield i,int(j)


def merge_robust(groups, threshold, strict, margin, cancel, log, *, gallery_builder, max_rounds=12):
    """Mutual best robust pairs; repeat only after recomputing evidence.

    Alternatives remain competitors even if their own merge fails. A close
    alternative is harmless only if it also passes a full compatibility
    check with the proposed partner. Saved groups are never changed here.
    """
    count = rounds = singletons = 0
    blocked = Counter()
    margin = max(margin, 1e-6)
    for _ in range(max_rounds):
        cancel()
        pairs = {}
        candidates = defaultdict(list)
        matrices = [np.stack(g['vectors']) for g in groups]
        screened = len(groups)*(len(groups)-1)//2
        for i,j in _near_pairs(matrices,threshold,cancel):
            cancel()
            screened -= 1
            ev = pair_evidence(groups[i],groups[j],threshold,strict,margin,cancel,
                               prepared=(matrices[i],matrices[j]))
            if not ev.accepted:
                blocked[ev.reason] += 1
            if not math.isfinite(ev.score):
                continue
            pairs[i,j] = ev
            candidates[i].append((ev.score,j,ev.accepted))
            candidates[j].append((ev.score,i,ev.accepted))
        blocked['далёкие группы'] += screened
        best = {}
        for i, rows in candidates.items():
            rows.sort()
            score,j,accepted = rows[0]
            if not accepted:
                continue
            if any(not pairs.get(tuple(sorted((j,k))), PairEvidence(math.inf,False,'')).accepted
                   for other,k,_ in rows[1:] if other-score < margin):
                blocked['конкурирующая группа'] += 1
                continue
            best[i] = j
        removed = set()
        for i,j in sorted(best.items()):
            cancel()
            if i>=j or best.get(j)!=i:
                continue
            a,b = groups[i],groups[j]
            # Mutual pairs are disjoint; all original photo constraints and
            # observations are retained for subsequent rounds.
            singletons += int(min(len(a['photos']),len(b['photos']))==1)
            log(f'Устойчивое объединение: образцов={len(a["members"])}+{len(b["members"])}; '
                f'оценка дистанции={pairs[i,j].score:.4f}')
            a['photos'].update(b['photos'])
            a['members'].extend(b['members'])
            a['vectors'].extend(b['vectors'])
            a['gallery'] = gallery_builder(core_vectors(a['vectors'],strict))
            a['robust'] = True
            removed.add(j)
        if not removed:
            break
        count += len(removed)
        rounds += 1
        groups = [g for i,g in enumerate(groups) if i not in removed]
    log(f'Устойчивое объединение ID: объединено={count}; одиночных={singletons}; раундов={rounds}; '
        f'групп осталось={len(groups)}; ' + '; '.join(f'{k}={v}' for k,v in sorted(blocked.items())))
    return groups
