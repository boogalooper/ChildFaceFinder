"""Conservative discovery-only temporal evidence. Never propagate recovered IDs."""
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analysis_cache import file_stamp
from identity_refinement import distances
from series_selector import read_photo_order_info, _sequence_number, _sequence_source


def normalized(face):
    v = np.asarray(face.embedding, dtype=np.float32)
    norm = float(np.linalg.norm(v))
    return v / norm if v.ndim == 1 and v.size and np.isfinite(v).all() and np.isfinite(norm) and norm > 1e-8 else None


def context_slots(analyses, assignments, anchors, cancel, *, max_gap_seconds, max_filename_gap, diagnostics, pairs=False):
    """An outer-frame ID and its unique middle-frame detection, supported by
    two other stable anchors and real capture timestamps. Includes weak boxes.
    All assignments are frozen by the caller; never extrapolate across cuts.
    With pairs=True, also yield one-sided proposals with right=None, only
    for unresolved faces with an existing embedding."""
    sequences = defaultdict(list)
    for a in analyses:
        cancel()
        p = Path(a.path)
        num = _sequence_number(p)
        if p.is_file() and num is not None and getattr(a, 'image_size', None):
            sequences[_sequence_source(p)].append((num, a))
    def box(a, f):
        w,h = a.image_size
        if min(w,h) <= 0:
            return None
        b = np.asarray(f.bbox, dtype=float) / [w,h,w,h]
        return b if b.shape == (4,) and np.isfinite(b).all() and np.all(b[2:] > b[:2]) else None
    def stable(x,y):
        if x is None or y is None:
            return False
        size = np.minimum(x[2:]-x[:2], y[2:]-y[:2])
        ratio = (x[2:]-x[:2])/(y[2:]-y[:2])
        return bool(np.all((ratio >= .75) & (ratio <= 1.33)) and
                    np.all(np.abs((x[:2]+x[2:]-y[:2]-y[2:])*.5) <= .35*size))
    def projected(b, shift):
        return None if b is None else b + np.tile(shift, 2)
    def motion(a, b, left, right, shared, minimum):
        # Estimate translation in normalized coordinates from independently
        # assigned anchors. Reject inconsistent motion instead of widening gates.
        rows = []
        for k in sorted(shared):
            x, y = box(a,left[k]), box(b,right[k])
            if x is None or y is None:
                continue
            ratio = (x[2:]-x[:2])/(y[2:]-y[:2])
            if not np.all((ratio >= .75) & (ratio <= 1.33)):
                continue
            rows.append((k,x,y,(y[:2]+y[2:]-x[:2]-x[2:])*.5))
        if len(rows) < minimum:
            return None, set()
        shift = np.median([r[3] for r in rows],axis=0)
        # Large pans are not assumed to be the same scene.
        if np.any(np.abs(shift) > .25):
            return None, set()
        good = {k for k,x,y,_ in rows if stable(projected(x,shift),y)}
        if len(good) < minimum or len(good)*2 <= len(rows):
            return None, set()
        return shift, good
    def known(a):
        return {assignments[id(f)]: f for f in a.faces if id(f) in anchors and id(f) in assignments}
    order_cache = {}
    def order(a):
        if a.path not in order_cache:
            order_cache[a.path] = read_photo_order_info(a.path)
        return order_cache[a.path]
    def time_ok(*aa):
        info = [order(a) for a in aa]
        try:
            return all(t.time_is_metadata for t in info) and all(
                0 <= (b.capture_time-a.capture_time).total_seconds() <= max_gap_seconds
                for a,b in zip(info,info[1:]))
        except (TypeError, OverflowError):
            return False
    for seq in sequences.values():
        seq.sort(key=lambda t:(t[0],str(t[1].path)))
        counts = Counter(i for i,_ in seq)
        for (pi,p),(ci,c),(ni,n) in zip(seq,seq[1:],seq[2:]):
            cancel()
            diagnostics['троек'] += 1
            if not (0 < ci-pi <= max_filename_gap and 0 < ni-ci <= max_filename_gap) or any(counts[i]!=1 for i in (pi,ci,ni)):
                diagnostics['разрыв или повтор номера'] += 1
                continue
            if any(getattr(a,'source_stamp',None) and file_stamp(a.path)!=a.source_stamp for a in (p,c,n)):
                diagnostics['файл изменился'] += 1
                continue
            left, middle, right = known(p),known(c),known(n)
            common = set(left) & set(right)
            occupied = {assignments[id(f)] for f in c.faces if id(f) in assignments}
            shared = common & set(middle)
            shift_l, good_l = motion(p,c,left,middle,shared,2)
            shift_r, good_r = motion(n,c,right,middle,shared,2)
            if len(good_l & good_r) < 2:
                diagnostics['мало стабильных опор'] += 1
                continue
            missing = common - occupied
            if not missing:
                diagnostics['нет отсутствующего ID'] += 1
                continue
            for name in sorted(missing):
                cancel()
                x,y = projected(box(p,left[name]),shift_l),projected(box(n,right[name]),shift_r)
                if not stable(x,y):
                    diagnostics['нестабильная область'] += 1
                    continue
                matches = [f for f in c.faces if stable(x,box(c,f)) and stable(box(c,f),y)]
                if len(matches) != 1:
                    diagnostics['нет единственной детекции в области'] += 1
                    continue
                f = matches[0]
                # Reject an occupied neighbouring slot, even if its identity
                # is not present in the middle frame.
                if any(k != name and stable(projected(box(a,g),shift),box(c,f))
                       for a, observations, shift in ((p,left,shift_l),(n,right,shift_r)) for k,g in observations.items()):
                    diagnostics['соседняя конкурирующая область'] += 1
                    continue
                if not time_ok(p,c,n):
                    diagnostics['нет подтверждения времени'] += 1
                    continue
                yield c,f,name,left[name],right[name]
        if not pairs:
            continue
        # Pair evidence only proposes a retry of an existing embedding.
        # A second independent gallery observation is required by the caller.
        for (pi,p),(ni,n) in zip(seq,seq[1:]):
            cancel()
            diagnostics['пар'] += 1
            if not 0 < ni-pi <= max_filename_gap or counts[pi]!=1 or counts[ni]!=1:
                continue
            if any(getattr(a,'source_stamp',None) and file_stamp(a.path)!=a.source_stamp for a in (p,n)):
                continue
            for src,dst in ((p,n),(n,p)):
                known_src,known_dst = known(src),known(dst)
                occupied = {assignments[id(f)] for f in dst.faces if id(f) in assignments}
                missing = set(known_src)-occupied
                if not missing:
                    continue
                shift, good = motion(src,dst,known_src,known_dst,set(known_src)&set(known_dst),1)
                if not good:
                    continue
                for name in sorted(missing):
                    x = projected(box(src,known_src[name]),shift)
                    matches = [f for f in dst.faces if stable(x,box(dst,f))]
                    if len(matches)!=1:
                        continue
                    f=matches[0]
                    if id(f) in assignments or normalized(f) is None:
                        continue
                    if any(k!=name and stable(projected(box(src,g),shift),box(dst,f)) for k,g in known_src.items()):
                        continue
                    if not time_ok(p,n):
                        continue
                    diagnostics['область по паре'] += 1
                    yield dst,f,name,known_src[name],None



def merge_context_groups(groups, entries, analyses, threshold, margin, cancel, log, *,
                         gallery_builder, max_gap_seconds, max_filename_gap):
    """One disjoint round; no saved-ID merges, no chain or geometry-only merge."""
    assignment = {id(entries[k][1]): i for i,g in enumerate(groups) for k in g['members']}
    diagnostics = Counter()
    proposals = defaultdict(set)
    direct_limit = min(.36, threshold)
    for a,f,target,left,right in context_slots(analyses, assignment, frozenset(assignment), cancel,
                max_gap_seconds=max_gap_seconds,max_filename_gap=max_filename_gap,diagnostics=diagnostics):
        other = assignment.get(id(f))
        if other is None or other == target:
            continue
        g,h = groups[target],groups[other]
        if g['photos'] & h['photos'] or (g['name'] and h['name']):
            diagnostics['конфликт ID'] += 1
            continue
        v = normalized(f)
        neighbors = [normalized(left),normalized(right)]
        if v is None or any(w is None or float(1-v@w)>direct_limit+1e-6 for w in neighbors):
            diagnostics['нет прямого биометрического согласия'] += 1
            continue
        va,vb = np.stack(g['vectors']),np.stack(h['vectors'])
        compatible = True
        for i in range(0,len(va),128):
            cancel()
            if np.any(1-va[i:i+128]@vb.T > threshold+1e-6):
                compatible = False
                break
        if not compatible:
            diagnostics['несовместимые группы'] += 1
            continue
        # All three observations must favour the proposed counterpart over
        # unrelated groups. Their own current groups are excluded only here.
        rivals = [q['gallery'] for k,q in enumerate(groups) if k not in (target,other)]
        if any(min((float(distances(r,w).min()) for r in rivals),default=2.) -
               float(distances(gg,w).min()) < max(margin,1e-6)
               for w,gg in [(v,g['gallery']),*((w,h['gallery']) for w in neighbors)]):
            diagnostics['конкурирующая группа'] += 1
            continue
        proposals[target].add(other)
        proposals[other].add(target)
    removed=set()
    for i, candidates in sorted(proposals.items()):
        cancel()
        if len(candidates)!=1:
            continue
        j=next(iter(candidates))
        if j<=i or proposals[j]!={i}:
            continue
        a,b=groups[i],groups[j]
        a['name']=a['name'] or b['name']
        a['photos'].update(b['photos'])
        a['members'].extend(b['members'])
        a['vectors'].extend(b['vectors'])
        a['gallery']=gallery_builder(a['vectors'])
        removed.add(j)
    log(f'Контекстное объединение ID: объединено={len(removed)}; ' + '; '.join(f'{k}={v}' for k,v in sorted(diagnostics.items())))
    return [g for i,g in enumerate(groups) if i not in removed]
