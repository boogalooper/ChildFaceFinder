"""Conservative identity refinement using frozen galleries and neighbouring frames."""
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def distances(gallery, vector):
    return np.clip(1 - gallery @ vector, 0, 2)


def merge_fragments(groups, threshold, strict, margin, cancel, log, *, gallery_builder=None):
    """Re-evaluate mutual best pairs after each bounded, fully checked round.

    Never merge two saved IDs or co-occurring faces. Singletons need two
    independent strong views, not merely one close neighbour.
    """
    margin = max(margin, 1e-6)
    merged = singletons = rounds = 0
    for _ in range(3 if gallery_builder else 1):
        candidates = defaultdict(list)
        galleries = [g['gallery'] for g in groups]
        for i, a in enumerate(groups):
            cancel()
            for j in range(i + 1, len(groups)):
                cancel()
                b = groups[j]
                if a['photos'] & b['photos'] or (a['name'] and b['name']):
                    continue
                d = np.clip(1 - galleries[i] @ galleries[j].T, 0, 2)
                closest = float(d.min())
                if closest > threshold:
                    continue
                support = singleton = False
                if min(len(a['photos']), len(b['photos']), *d.shape) >= 2:
                    rows, cols = linear_sum_assignment((d <= strict + 1e-6).astype(int), maximize=True)
                    support = np.count_nonzero(d[rows, cols] <= strict + 1e-6) >= 2
                elif not a['name'] and not b['name']:
                    # No saved gallery samples: each vector comes from a distinct
                    # current photo. Require a genuinely different second view.
                    small, large = (a, b) if len(a['photos']) == 1 else (b, a)
                    if len(small['photos']) == 1 and len(large['photos']) >= 2:
                        v = small['vectors'][0]
                        g = large['gallery']
                        ds = distances(g, v)
                        strong = np.flatnonzero(ds <= strict + 1e-6)
                        singleton = any(float(g[x] @ g[y]) <= .96 for k,x in enumerate(strong) for y in strong[k+1:])
                        support = singleton
                if support:
                    va, vb = np.stack(a['vectors']), np.stack(b['vectors'])
                    for start in range(0, len(va), 128):
                        cancel()
                        if np.any(1 - va[start:start+128] @ vb.T > threshold + 1e-6):
                            support = False
                            break
                for owner, other in ((i, j), (j, i)):
                    rows = candidates[owner]
                    rows.append((closest, other, support, singleton))
                    rows.sort()
                    del rows[2:]
        best = {i: rows[0] for i, rows in candidates.items()
                if rows[0][2] and (len(rows) == 1 or rows[1][0] - rows[0][0] >= margin)}
        removed = set()
        for i, (_, j, _, singleton) in sorted(best.items()):
            cancel()
            if i >= j or j not in best or best[j][1] != i:
                continue
            a, b = groups[i], groups[j]
            a['name'] = a['name'] or b['name']
            a['photos'].update(b['photos'])
            a['members'].extend(b['members'])
            a['vectors'].extend(b['vectors'])
            if gallery_builder:
                a['gallery'] = gallery_builder(a['vectors'])
            removed.add(j)
            singletons += int(singleton)
        if not removed:
            break
        merged += len(removed)
        rounds += 1
        groups = [g for i, g in enumerate(groups) if i not in removed]
    log(f'Уточнение ID: объединено фрагментов {merged}; одиночных={singletons}; раундов={rounds}')
    return groups


def resolve_photo(rows, names, threshold, margin, occupied, cancel):
    """Global assignment of remaining faces with explicit unmatched columns.

    rows: (face, per-gallery distances, old match info). Strict anchors are
    locked. A contested solution must beat the best alternative assignment.
    """
    if not rows or not names:
        return []
    margin = max(margin, 1e-6)
    raw = np.asarray([[float(d.min()) for d in ds] for _, ds, _ in rows])
    gain = np.maximum(0, threshold - raw)
    gain[:, [i for i, name in enumerate(names) if name in occupied]] = 0
    gain[raw > raw.min(axis=1, keepdims=True) + max(.04, 2 * margin)] = 0
    # Multiple *distinct* samples can help a near-tie, never rescue an
    # above-threshold match or turn a strong individual match into another ID.
    for r, (_, ds, _) in enumerate(rows):
        order = np.argsort(raw[r], kind='stable')
        if len(order) < 2 or raw[r, order[1]] - raw[r, order[0]] >= margin:
            continue
        for c in order:
            if raw[r, c] - raw[r, order[0]] >= margin or gain[r, c] <= 0:
                continue
            vals = np.sort(ds[c])
            if len(vals) >= 2 and vals[1] <= threshold - margin:
                # A bounded bonus; still subject to the global margin test.
                gain[r, c] += min(margin, max(0., threshold - float(vals[1]) - margin))
    active = np.flatnonzero(np.any(gain > 0, axis=0))
    weights = np.pad(gain[:, active], ((0, 0), (0, len(rows))))
    rr, cc = linear_sum_assignment(weights, maximize=True)
    total = float(weights[rr, cc].sum())
    result = []
    for r, col in zip(rr, cc):
        cancel()
        face, _, old = rows[r]
        if col >= len(active) or weights[r, col] <= 0:
            problem = old[5] or 'два лица одного кадра претендуют на один ID'
            result.append((face, (None, *old[1:5], problem)))
            continue
        c = int(active[col])
        # An uncontested face with a clear biometric winner can be accepted
        # at the configured threshold; contested edges need global margin.
        alternative = min((j for j in range(len(names)) if j != c),
                          key=lambda j: raw[r, j], default=None)
        clear = (alternative is None or raw[r, alternative] - raw[r, c] >= margin)
        # Do not let a close second face steal the same identity.
        rivals = [raw[k, c] for k in range(len(rows)) if k != r and gain[k, c] > 0]
        uncontested = clear and (not rivals or min(rivals) - raw[r, c] >= margin)
        gap = float("inf")
        if not uncontested:
            saved = weights[r, col]
            weights[r, col] = -1
            ar, ac = linear_sum_assignment(weights, maximize=True)
            gap = total - float(weights[ar, ac].sum())
            weights[r, col] = saved
        if gap + 1e-8 < margin:
            problem = old[5] or 'неоднозначное назначение лиц одного кадра'
            result.append((face, (None, *old[1:5], problem)))
            continue
        result.append((face, (names[c], names[c], float(raw[r, c]),
                              names[alternative] if alternative is not None else None,
                              float(raw[r, alternative]) if alternative is not None else None, None)))
    return result


def refine_neighbours(analyses, details, names, galleries, threshold, margin,
                      eligible, cancel, log, *, max_gap_seconds=12., anchor_ids=None, allow_partial=False,
                      discovery_context=False, max_filename_gap=1):
    """Fill ambiguous detections only between two stable, adjacent group shots.

    No new faces/IDs; no propagation of recovered matches. Coordinates merely
    corroborate a biometric candidate already within threshold and near the best.
    """
    from series_selector import read_photo_order_info, _sequence_number, _sequence_source

    if not any(len(a.faces) >= 2 and any(details.get(id(f), (None,))[0] is None
                                         and eligible(f) for f in a.faces) for a in analyses):
        return
    frozen = dict(details)
    sources = defaultdict(list)
    for a in analyses:
        cancel()
        p = Path(a.path)
        if not p.is_file():
            continue
        number = _sequence_number(p)
        if number is not None:
            sources[_sequence_source(p)].append((number, a))
    gallery_by_name = dict(zip(names, galleries))
    margin = max(margin, 1e-6)

    def box(a, f):
        w, h = getattr(a, 'image_size', None) or (0, 0)
        if not w or not h:
            return None
        b = np.asarray(f.bbox, dtype=float) / [w, h, w, h]
        return b if np.isfinite(b).all() and np.all(b[2:] > b[:2]) else None

    def geometry(a, f, b, g):
        x, y = box(a, f), box(b, g)
        if x is None or y is None:
            return False
        size = np.minimum(x[2:]-x[:2], y[2:]-y[:2])
        ratio = (x[2:]-x[:2]) / (y[2:]-y[:2])
        return (np.all((ratio >= .75) & (ratio <= 1.33)) and
                np.all(np.abs((x[:2]+x[2:]-y[:2]-y[2:])*.5) <= .35*size))

    def known(a):
        return {frozen[id(f)][0]: f for f in a.faces
                if id(f) in frozen and (anchor_ids is None or id(f) in anchor_ids)
                and frozen[id(f)][0] is not None
                and frozen[id(f)][5] is None and eligible(f, anchor=True)}

    recovered = 0
    order_cache = {}
    def order(a):
        if a.path not in order_cache:
            order_cache[a.path] = read_photo_order_info(a.path)
        return order_cache[a.path]

    for seq in sources.values():
        seq.sort(key=lambda t: (t[0], str(t[1].path)))
        counts = defaultdict(int)
        for number, _ in seq:
            counts[number] += 1
        for (pi, prev), (ci, cur), (ni, nxt) in zip(seq, seq[1:], seq[2:]):
            cancel()
            gap = max(1, max_filename_gap) if discovery_context else 1
            if not (0 < ci-pi <= gap and 0 < ni-ci <= gap) or any(counts[i] != 1 for i in (pi,ci,ni)):
                continue
            p, c, n = known(prev), known(cur), known(nxt)
            occupied = {frozen[id(f)][0] for f in cur.faces
                        if id(f) in frozen and frozen[id(f)][0] is not None}
            if discovery_context:
                # Unrelated people can enter or leave. Require two independently
                # grouped, geometrically stable anchors in all three frames.
                shared = set(p) & set(c) & set(n)
                stable = {k for k in shared if geometry(prev,p[k],cur,c[k])
                          and geometry(cur,c[k],nxt,n[k]) and geometry(prev,p[k],nxt,n[k])}
                if len(stable) < 2:
                    continue
                missing = (set(p) & set(n)) - occupied
            else:
                if set(p) != set(n) or len(p) < 2 or not c or not set(c) <= set(p):
                    continue
                complete = len(prev.faces) == len(cur.faces) == len(nxt.faces) == len(p)
                if not complete and (not allow_partial or len(c) < 2):
                    continue
                if not all(geometry(prev,p[k],cur,c[k]) and geometry(cur,c[k],nxt,n[k]) for k in c):
                    continue
                if allow_partial and not all(geometry(prev,p[k],nxt,n[k]) for k in p):
                    continue
                if not occupied <= set(p):
                    continue
                missing = set(p) - occupied
                if not allow_partial and set(p) - set(c) != missing:
                    continue
            unknown = [f for f in cur.faces if frozen.get(id(f), (None,))[0] is None]
            if len(missing) != 1 or not unknown or (not (allow_partial or discovery_context) and len(unknown) != 1):
                continue
            name = next(iter(missing))
            # Uniqueness is checked before biometric eligibility: do not use
            # a different nearby detection just because the actual face failed.
            candidates = [f for f in unknown if geometry(prev,p[name],cur,f)
                          and geometry(cur,f,nxt,n[name])]
            if len(candidates) != 1:
                continue
            f = candidates[0]
            if not eligible(f):
                continue
            if any((k in p and geometry(prev,p[k],cur,f)) or (k in n and geometry(cur,f,nxt,n[k])) for k in occupied):
                continue
            v = np.asarray(f.embedding, dtype=np.float64)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            d = float(distances(gallery_by_name[name], v).min())
            old = frozen[id(f)]
            if d > threshold or d > old[2]+margin or old[2] > threshold or not np.isfinite(old[2]):
                continue
            # Require direct agreement with both neighbouring observations.
            direct_limit = min(.40, threshold) if discovery_context else threshold
            if any(float(distances(np.asarray([g.embedding / np.linalg.norm(g.embedding)]), v).min()) > direct_limit
                   for g in (p[name], n[name])):
                continue
            # Read capture metadata only after cheap biometric/geometric checks.
            pinfo, cinfo, ninfo = order(prev), order(cur), order(nxt)
            if discovery_context and (ci-pi > 1 or ni-ci > 1) and not all(x.time_is_metadata for x in (pinfo,cinfo,ninfo)):
                continue
            if any(x.time_is_metadata and y.time_is_metadata and
                   abs((y.capture_time-x.capture_time).total_seconds()) > max_gap_seconds
                   for x,y in ((pinfo,cinfo),(cinfo,ninfo))):
                continue
            alternatives = [(float(distances(g, v).min()), k) for k,g in gallery_by_name.items() if k != name]
            other_d, other = min(alternatives, default=(None,None))
            if (allow_partial or discovery_context) and other_d is not None and d > other_d + margin:
                continue
            details[id(f)] = (name, name, d, other, other_d, None)
            recovered += 1
    log(f'Контекст серии: уточнено лиц {recovered}')


def refine_reference_matches(analyses, details, references, threshold, margin,
                             eligible, cancel, log, *, anchor_ids, max_gap_seconds=12.,
                             verbose=False, progress=None):
    """Resolve only undecided reference matches using frozen original galleries.

    Confirmed assignments stay occupied. No new names, no self-training from
    rescued faces, and no relaxation of the biometric threshold. Context uses
    only independently confirmed first-pass anchors, never the new decisions.
    """
    from time import perf_counter

    started = perf_counter()
    names = references.person_ids
    galleries = [references.matrix[references.ref_person_indices == i]
                 for i in range(len(names))]
    if not names or any(not len(g) for g in galleries):
        log('Уточнение эталонов: нет пригодных галерей')
        return {}, {}
    # Independently confirmed first-pass observations can corroborate an
    # original named reference, but must never lower its biometric distance.
    # Keep one sample per photo and at most eight diverse session anchors.
    anchors = defaultdict(list)
    for a in analyses:
        cancel()
        for f in a.faces:
            info = details[id(f)]
            if id(f) in anchor_ids and info[0] is not None and not info[5] and eligible(f, anchor=True):
                v = np.asarray(f.embedding, dtype=np.float64)
                anchors[info[0]].append((info[2], a.path, (v / np.linalg.norm(v)).astype(np.float32)))
    for name, candidates in anchors.items():
        selected = []
        photos = set()
        for d, path, v in sorted(candidates, key=lambda x: (x[0], str(x[1]))):
            if path in photos or any(float(v @ old[2]) > .96 for old in selected):
                continue
            selected.append((d, path, v))
            photos.add(path)
            if len(selected) == 8:
                break
        anchors[name] = selected

    recovered = {}
    considered = 0
    for a in analyses:
        cancel()
        occupied = {details[id(f)][0] for f in a.faces if details[id(f)][0] is not None}
        rows = []
        for f in a.faces:
            old = details[id(f)]
            if old[0] is not None or not eligible(f):
                continue
            if not np.isfinite(old[2]) or old[2] > threshold:
                continue
            v = np.asarray(f.embedding, dtype=np.float64)
            v = (v / np.linalg.norm(v)).astype(np.float32)
            ds = []
            for name, g in zip(names, galleries):
                d = distances(g, v)
                i = int(np.argmin(d))
                best = float(d[i])
                # Identical/nearly identical reference files do not count as
                # two confirmations. Session samples must come from another
                # photo and be distinct from the best original sample.
                other = [float(d[j]) for j in range(len(g))
                         if j != i and float(g[i] @ g[j]) <= .96]
                other.extend(float(distances(sample[None, :], v)[0])
                             for _, path, sample in anchors.get(name, ())
                             if path != a.path and float(g[i] @ sample) <= .96)
                ds.append(np.asarray([best, max(best, min(other))] if other else [best]))
            # Original named references must independently support a candidate.
            best_distance = min(float(d.min()) for d in ds)
            if best_distance > threshold:
                continue
            # A locked identity is still a biometric competitor. Do not
            # assign a different name merely because the best slot is taken.
            if any(name in occupied and float(d.min()) <= best_distance + max(margin, 1e-6)
                   for name, d in zip(names, ds)):
                continue
            rows.append((f, ds, old))
        considered += len(rows)
        raw_best = {id(f): min(float(d.min()) for d in ds) for f, ds, _ in rows}
        for f, info in resolve_photo(rows, names, threshold, margin, occupied, cancel):
            if info[0] is not None and info[2] <= raw_best[id(f)] + max(margin, 1e-6) + 1e-6:
                details[id(f)] = info
                recovered[id(f)] = 'reference-refinement'
                if verbose:
                    log(f'{a.path.name}: уточнение по галерее; ID={info[0]}; distance={info[2]:.4f}; bbox={f.bbox}')
    log(f'Уточнение эталонов: кандидатов={considered}; определено={len(recovered)}; '
        f'время={perf_counter()-started:.3f} с')
    if progress:
        progress(0, 0, 'Контекстная проверка эталонов…')
    started = perf_counter()
    before = {k for k, info in details.items() if info[0] is not None}
    # The earlier context routine requires all known participants to be
    # independent first-pass anchors, and does not propagate recovered matches.
    refine_neighbours(analyses, details, names, galleries, threshold, margin,
                      eligible, cancel, log, max_gap_seconds=max_gap_seconds,
                      anchor_ids=anchor_ids, allow_partial=True)
    contextual = {k: 'series-context' for k, info in details.items()
                  if k not in before and info[0] is not None}
    if verbose and contextual:
        for a in analyses:
            for f in a.faces:
                if id(f) in contextual:
                    log(f'{a.path.name}: уточнение по серии; ID={details[id(f)][0]}; distance={details[id(f)][2]:.4f}; bbox={f.bbox}')
    log(f'Контекст эталонов: определено={len(contextual)}; время={perf_counter()-started:.3f} с')
    return recovered, contextual


def missing_face_candidates(analyses, details, anchor_ids, eligible, cancel, max_gap_seconds=12., *,
                            max_filename_gap=5, diagnostics=None, flexible=False, support_ids=None):
    """Absent slots between two adjacent, corroborating group frames.

    This is only a prediction of a region for a fresh detection, never an ID
    assignment. Do not retry if any existing detection occupies that region.
    """
    from series_selector import read_photo_order_info, _sequence_number, _sequence_source
    reasons = diagnostics if diagnostics is not None else defaultdict(int)
    def count(reason):
        reasons[reason] = reasons.get(reason, 0) + 1

    sequences = defaultdict(list)
    for a in analyses:
        cancel()
        p = Path(a.path)
        num = _sequence_number(p)
        if p.is_file() and num is not None and getattr(a, 'image_size', None):
            sequences[_sequence_source(p)].append((num, a))
        else:
            count("кадры без номера или геометрии")
    def box(a, f):
        w, h = a.image_size
        if min(w, h) <= 0:
            return None
        b = np.asarray(f.bbox, dtype=float) / [w, h, w, h]
        return b if b.shape == (4,) and np.isfinite(b).all() and np.all(b[2:] > b[:2]) else None
    def stable(x, y):
        if x is None or y is None:
            return False
        size = np.minimum(x[2:]-x[:2], y[2:]-y[:2])
        ratio = (x[2:]-x[:2]) / (y[2:]-y[:2])
        return bool(np.all((ratio >= .75) & (ratio <= 1.33)) and
                    np.all(np.abs((x[:2]+x[2:]-y[:2]-y[2:])*.5) <= .35*size))
    def known(a):
        return {details[id(f)][0]: f for f in a.faces if
                details[id(f)][0] is not None and not details[id(f)][5] and
                ((id(f) in anchor_ids and eligible(f, anchor=True)) or
                 (flexible and support_ids is not None and id(f) in support_ids and
                  f.det_score >= .40 and eligible(f)))}
    def occupied(a):
        return {details[id(f)][0] for f in a.faces if details.get(id(f), (None,))[0] is not None}
    order_cache = {}
    def order(a):
        if a.path not in order_cache:
            order_cache[a.path] = read_photo_order_info(a.path)
        return order_cache[a.path]
    result = []
    for rows in sequences.values():
        rows.sort(key=lambda t: (t[0], str(t[1].path)))
        counts = defaultdict(int)
        for number, _ in rows:
            counts[number] += 1
        for (pi, prev), (ci, cur), (ni, nxt) in zip(rows, rows[1:], rows[2:]):
            cancel()
            count("троек проверено")
            if any(counts[i] != 1 for i in (pi, ci, ni)):
                count("повтор номера")
                continue
            if not (0 < ci-pi <= max_filename_gap and 0 < ni-ci <= max_filename_gap):
                count("разрыв номеров")
                continue
            p, c, n = known(prev), known(cur), known(nxt)
            common = set(p) & set(n)
            present = occupied(cur)
            shared = set(c) & common
            # A stable core is sufficient to propose a crop, never to assign
            # an identity. The fresh observation must still pass all match gates.
            if len(shared) < (1 if flexible else 2):
                count("мало общих опорных лиц")
                continue
            if not flexible and not present <= (occupied(prev) & occupied(nxt)):
                count("изменился состав среднего кадра")
                continue
            missing = common - present
            if not missing or (not flexible and len(missing) != 1):
                count("нет пропущенной цели" if flexible else "нет единственной пропущенной цели")
                continue
            if not all(stable(box(prev,p[k]),box(nxt,n[k])) for k in shared):
                count("нестабильная геометрия соседей")
                continue
            if not all(stable(box(prev,p[k]),box(cur,c[k])) and stable(box(cur,c[k]),box(nxt,n[k])) for k in shared):
                count("нестабильная геометрия среднего кадра")
                continue
            shift = np.zeros(2)
            if flexible:
                # Correct a small common displacement, without inferring large
                # movements from a single person or extrapolating across cuts.
                fraction = (ci-pi)/(ni-pi)
                shifts = []
                for k in sorted(shared):
                    left, middle, right = box(prev,p[k]), box(cur,c[k]), box(nxt,n[k])
                    interpolated = left*(1-fraction) + right*fraction
                    shifts.append((middle[:2]+middle[2:]-interpolated[:2]-interpolated[2:])*.5)
                shift = np.median(shifts, axis=0)
            else:
                fraction = .5
            for name in sorted(missing):
                if not stable(box(prev,p[name]),box(nxt,n[name])):
                    count("нестабильная геометрия цели")
                    continue
                prediction = box(prev,p[name])*(1-fraction) + box(nxt,n[name])*fraction
                if flexible:
                    # Small correction relative to the missing face itself.
                    if np.any(np.abs(shift) > .35*(prediction[2:]-prediction[:2])):
                        count("слишком большое смещение цели")
                        continue
                    prediction += np.tile(shift, 2)
                if np.any(prediction < 0) or np.any(prediction > 1):
                    count("область за пределами кадра")
                    continue
                # Even a weak/unknown detection in the slot means this is not a
                # missing-face case. Avoid any new identity over an existing face.
                blocked = False
                for f in cur.faces:
                    b = box(cur, f)
                    if b is None:
                        blocked = True
                        break
                    overlap = np.maximum(0, np.minimum(b[2:],prediction[2:])-np.maximum(b[:2],prediction[:2]))
                    if np.prod(overlap) > .10 * min(np.prod(b[2:]-b[:2]),np.prod(prediction[2:]-prediction[:2])):
                        blocked = True
                        break
                if blocked:
                    count("область уже занята")
                    continue
                # For completely missing detections, require real capture times,
                # not copied filesystem timestamps.
                times = [order(a) for a in (prev,cur,nxt)]
                if not all(t.time_is_metadata for t in times):
                    count("нет времени съёмки")
                    continue
                if any(not 0 <= (b.capture_time-a.capture_time).total_seconds() <= max_gap_seconds
                       for a,b in zip(times,times[1:])):
                    count("разрыв времени или обратный порядок")
                    continue
                w,h = cur.image_size
                bbox = tuple(int(round(x)) for x in prediction * [w,h,w,h])
                if min(bbox[2]-bbox[0],bbox[3]-bbox[1]) < 24:
                    count("слишком малая область")
                    continue
                result.append((cur,bbox,name,p[name],n[name]))
                count("свободная область найдена")
    return result
