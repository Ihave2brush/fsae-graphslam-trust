"""Cheap distance-stratified selection and strict/capped budget accounting."""

import numpy as np

from .large import LargeDesign


def budget(k, available, landmarks, rate, covered=True):
    b = k * rate // 100
    if not k or not covered or b < landmarks:
        return b, None, "empty" if not k else "coverage" if not covered else "budget"
    return b, min(b, available), "gate_capped" if b > available else "strict"


def stratified(d, b, far, quota, gap):
    model = LargeDesign(d)
    model.check(b)
    s = np.r_[0, np.linalg.norm(d.odom[:, :2], axis=1).cumsum()][d.pose]
    distant = np.linalg.norm(d.obs, axis=1) >= far
    first = np.array([g[0] for g in model.groups])
    chosen = np.zeros(model.k, bool)
    chosen[first] = True
    remaining = b - d.count
    # Quota rounds use only spaced far observations, including the coverage seed.
    representatives = [[g[0]] if distant[g[0]] else [] for g in model.groups]
    for n in range(quota):
        for group, reps in zip(model.groups, representatives, strict=True):
            if not remaining or len(reps) > n:
                continue
            options = group[distant[group] & ~chosen[group]]
            if reps:
                options = options[s[options] - s[reps[-1]] >= gap]
            if len(options):
                reps.append(options[0])
                chosen[options[0]] = True
                remaining -= 1
    missing = sum(quota - len(r) for r in representatives)
    times = d.time_s[d.pose]
    distance = np.full(model.k, np.inf)
    for g in model.groups:
        distance[g] = np.abs(times[g, None] - times[g[chosen[g]]]).min(axis=1)
    for band in (~distant, distant):
        eligible = band & ~chosen
        while remaining and eligible.any():
            for g in model.groups:
                ids = g[eligible[g]]
                if not len(ids):
                    continue
                j = ids[distance[ids].argmax()]
                chosen[j] = True
                eligible[j] = False
                distance[g] = np.minimum(distance[g], abs(times[g] - times[j]))
                remaining -= 1
                if not remaining:
                    break
    return np.flatnonzero(chosen), missing


def reliable_range(series, tolerance, q):
    # Each entry is (caller-defined distance, error); None means no geometric opportunity.
    streak = 0
    first = None
    for i, item in enumerate(series):
        streak = streak + 1 if item is not None and item[1] <= tolerance else 0
        if streak == q:
            first = i
            break
    if first is None:
        return dict(confirmed=False, start=0.0, confirmed_m=0.0, relapse=None, loss=None)
    later = [x[1] for x in series[first + 1 :] if x is not None]
    return dict(
        confirmed=True,
        start=series[first - q + 1][0],
        confirmed_m=series[first][0],
        relapse=any(x > tolerance for x in later) if later else None,
        loss=any(not np.isfinite(x) for x in later) if later else None,
    )
