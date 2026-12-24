"""Evaluate at the current prefix only, with external station and side labels."""

import sys
from pathlib import Path

import numpy as np
from bridge import scene
from diagnose import cfg
from paired import choices
from phases import run

from fsae_graphslam.core import initialize, optimize, unpack
from fsae_graphslam.elements import elements
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import center, modes


def geometry(raw, t, meta, i):
    if meta:
        return (
            np.array(meta["s"]),
            np.array(meta["seen_ids"]),
            elements[0]["cone_spacing_m"],
            meta["length"],
        )
    base = center(np.arange(0, 50.01, 3.5), i / 12, 15)
    normal = np.c_[-np.sin(base[:, 2]), np.cos(base[:, 2])]
    cones = (
        base[:, None, :2] + normal[:, None, :] * np.array([1, -1])[None, :, None] * 1.864
    ).reshape(-1, 2)
    dist = np.linalg.norm(t[1][:, None] - cones, axis=2)
    assert dist.min(axis=1).max() < 1e-7
    return 10 * raw.time_s, dist.argmin(axis=1), 3.5, 50


def evaluate(raw, t, geo, u, f, y):
    s, index, spacing, length = geo
    delta = index // 2 * spacing - s[f]
    err = np.full(len(index), np.inf)
    err[u.landmarks] = np.linalg.norm(unpack(u.data, y)[1] - t[1][u.landmarks], axis=1)
    ids = raw.cone[raw.pose == f]
    limits = []
    gaps = []
    bins = []
    for side in range(2):
        last = None
        gap = 0
        blocked = False
        for lo in range(0, 20, 5):
            g = ids[(index[ids] % 2 == side) & (delta[ids] > lo) & (delta[ids] <= lo + 5)]
            n = (err[g] <= 0.30).sum()
            possible = np.arange(0, length + 1e-9, spacing) - s[f]
            bins.append(
                f"{n}/{len(g)}"
                if len(g)
                else ("outside" if ((possible > lo) & (possible <= lo + 5)).any() else "absent")
            )
            if blocked:
                continue
            if not len(g):
                gap += 5
                gaps.append(gap)
                continue
            gap = 0
            if n / len(g) < 0.5:
                blocked = True
                last = last or 0
            else:
                last = min(length - s[f], lo + 5)
        limits.append(last)
    active = ids[(delta[ids] > 0) & (delta[ids] <= 20) & np.isfinite(err[ids])]
    return dict(
        look=np.nan if None in limits else min(limits),
        bins=" ".join(bins),
        empty=len(gaps),
        maxgap=max(gaps, default=0),
        estimated_rmse=np.sqrt(np.mean(err[active] ** 2)) if len(active) else np.nan,
    )


def timeline(args):
    i, seed, case, params, rates = args
    raw, t, meta = scene(i, seed)
    geo = geometry(raw, t, meta, i)
    v, _ = generate(raw, modes[1], **params)
    a = risk(v.data)["risk"]
    rows = []
    warm = False
    for f in sorted(set(range(0, len(raw.time_s), 5)) | {len(raw.time_s) - 1}):
        key = dict(scene=cfg["scenes"][i], seed=seed, case=case, frame=f)
        u = prefix(v, f + 1)
        if u is None:
            rows.append(dict(**key, reason="timeline" if not f else "empty"))
            continue
        d = u.data
        x = initialize(d, "median")
        m = Reliable(d, x, a[: len(d.obs)])
        warm |= m.k >= 2 * d.count
        for r in rates:
            target = r * m.k // 100
            b = max(target, d.count)
            key2 = dict(**key, rate=r, b=b, K=m.k, L=d.count, warm=warm, floor=target < b)
            if target < b:
                rows.append(dict(**key2, reason="budget"))
            methods = choices(m, b) if r < 100 else {"Full": lambda k=m.k: list(range(k))}
            for name, fn in methods.items():
                ids = list(fn())
                assert len(set(ids)) == b and len(np.unique(d.cone[ids])) == d.count
                y, info = optimize(d, x, ids=ids, huber=2, max_iter=240)
                result = (
                    evaluate(raw, t, geo, u, f, y) if info["reason"] in ("step", "gradient") else {}
                )
                rows.append(dict(**key2, method=name, reason=info["reason"], **result))
    return rows


if __name__ == "__main__":
    jobs = [(1, s, c, p, [50, 90, 100]) for s in cfg["seeds"] for c, p in cfg["cases"].items()]
    run(Path(sys.argv[1]), jobs, timeline)
