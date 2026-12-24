"""Evaluation-only injection. Original identity is never stored on the returned Dataset."""

from dataclasses import replace

import numpy as np


def exchange(
    d,
    stations,
    points,
    rate,
    mode,
    minimum,
    burst,
    *,
    onset=False,
    complete_only=False,
    eligible_only=False,
    adjacency=None,
    rejected=None,
):
    if mode not in ("adjacent_same_side", "nearest_other") or not 0 <= rate <= 1 or burst < 1:
        raise ValueError("swap parameters")
    eligible = np.linalg.norm(d.obs, axis=1) >= minimum
    frames = [{} for _ in d.time_s]
    first = {}
    for k, (i, j) in enumerate(zip(d.pose, d.cone, strict=True)):
        first.setdefault(j, i)
        if eligible[k]:
            frames[i][j] = k
    edges = []
    candidates = set()
    for f, ids in enumerate(frames):
        for j in ids:
            others = [h for h in ids if h != j]
            if mode == "nearest_other" and others:
                others = [min(others, key=lambda h: (np.linalg.norm(points[h] - points[j]), h))]
            elif adjacency is not None:
                others = [h for h in others if (stations[j], stations[h]) in adjacency]
            else:
                others = [h for h in others if stations[h] - stations[j] == 2]
            for h in others:
                edges.append((f, min(j, h), max(j, h)))
                candidates.update([ids[j], ids[h]])
    rng = np.random.default_rng([d.seed, 611])
    edges = sorted(set(edges))
    rng.shuffle(edges)
    denominator = np.count_nonzero(eligible) if eligible_only else len(d.obs)
    target = int(rate * denominator / 2)
    taken = np.zeros(len(d.obs), bool)
    cone = d.cone.copy()
    events = []
    used_frames = set()
    for start, j, h in edges:
        if len(events) >= target:
            break
        if onset and min(first[j], first[h]) != start and max(first[j], first[h]) != start:
            continue
        if onset and any(
            f >= len(frames) or j not in frames[f] or h not in frames[f]
            for f in range(start, start + burst + 1)
        ):
            continue
        pairs = []
        reason = "complete"
        for f in range(start, start + burst):
            if len(events) + len(pairs) >= target:
                reason = "quota"
                break
            if f >= len(frames) or j not in frames[f] or h not in frames[f]:
                reason = "visibility"
                break
            a, b = frames[f][j], frames[f][h]
            if taken[a] or taken[b]:
                reason = "overlap"
                break
            pairs.append((f, a, b))
        if complete_only:
            # Do not merge adjacent events on the same pair into a longer run.
            if (
                len(pairs) != burst
                or (start - 1, j, h) in used_frames
                or (start + burst, j, h) in used_frames
            ):
                if rejected is not None:
                    key = "adjacent" if len(pairs) == burst else reason
                    rejected[key] = rejected.get(key, 0) + 1
                continue
            used_frames.update((f, j, h) for f, _, _ in pairs)
        for f, a, b in pairs:
            taken[[a, b]] = True
            cone[a], cone[b] = h, j
            events.append((start, f, a, b, int(j), int(h), len(pairs), reason))
        if onset and pairs:
            break
    assert np.count_nonzero(cone != d.cone) == 2 * len(events)
    return replace(d, cone=cone), events, len(candidates)
