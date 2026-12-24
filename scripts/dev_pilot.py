"""Development-only single-budget paired diagnostics. All thresholds are exploratory."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from bridge import scene
from diagnose import cfg, solved

from fsae_graphslam.core import initialize, optimize, unpack
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import center, modes


def ahead(raw, truth, view, y, f):
    """Tier 1 R12 only. Match evaluator IDs to their generating station."""
    p, m = truth
    stations = np.arange(0, 50.01, 3.5)
    base = center(stations, 1 / 12, 15)
    normal = np.c_[-np.sin(base[:, 2]), np.cos(base[:, 2])]
    cones = (
        base[:, None, :2] + normal[:, None, :] * np.array([1, -1])[None, :, None] * 1.864
    ).reshape(-1, 2)
    dist = np.linalg.norm(m[:, None] - cones, axis=2)
    index = dist.argmin(axis=1)
    assert dist.min(axis=1).max() < 1e-7
    delta = stations[index // 2] - 10 * raw.time_s[f]
    err = np.full(len(m), np.inf)
    err[view.landmarks] = np.linalg.norm(unpack(view.data, y)[1] - m[view.landmarks], axis=1)
    ids = raw.cone[raw.pose == f]
    limits = []
    empty = 0
    maxgap = 0
    bins = []
    width = cfg["lookahead"]["width"]
    for side in range(2):
        last = None
        gap = 0
        blocked = False
        for lo in np.arange(0, 20, width):
            g = ids[(index[ids] % 2 == side) & (delta[ids] > lo) & (delta[ids] <= lo + width)]
            passed = (err[g] <= cfg["lookahead"]["tolerance"]).sum()
            bins.append(f"{passed}/{len(g)}")
            if blocked:
                continue
            if not len(g):
                empty += 1
                gap += width
                maxgap = max(gap, maxgap)
                continue
            gap = 0
            if passed / len(g) < cfg["lookahead"]["required"]:
                if last is None:
                    last = 0.0
                blocked = True
            else:
                last = min(50 - 10 * raw.time_s[f], lo + width)
        limits.append(last)
    return dict(
        look=min(limits) if None not in limits else np.nan,
        empty=empty,
        maxgap=maxgap,
        bins=" ".join(bins),
    )


def prefixes(raw, t, v, a, case):
    rows = []
    warmed = False
    for f in sorted(
        set(range(0, len(raw.time_s), cfg["lookahead"]["stride"])) | {len(raw.time_s) - 1}
    ):
        u = prefix(v, f + 1)
        key = dict(case=case, frame=f)
        if u is None:
            rows.append(dict(**key, status="timeline" if f == 0 else "empty"))
            continue
        d = u.data
        k = len(d.obs)
        warmed |= k >= 2 * d.count
        key.update(K=k, L=d.count, warm=warmed)
        x = initialize(d, "median")
        model = Reliable(d, x, a[:k], **cfg["design"])
        b = int(k * cfg["retention"])
        if b < d.count:
            rows.append(dict(**key, status="infeasible", b=b))
        for label, ids in [
            ("Full", range(k)),
            ("Uniform", model.uniform(max(b, d.count))),
            ("D", LargeDesign.greedy(model, max(b, d.count))),
            ("joint", model.greedy(max(b, d.count), safe=True)),
        ]:
            ids = list(ids)
            y, info = optimize(d, x, ids=ids)
            status = info["reason"]
            if status in ("step", "gradient"):
                key2 = ahead(raw, t, u, y, f)
                status = "floor" if label != "Full" and b < d.count else "ok"
            else:
                key2 = {}
            rows.append(dict(**key, method=label, status=status, b=len(ids), **key2))
    return rows


def pilot(out):
    results = []
    factors = []
    times = []
    for index, name in enumerate(cfg["scenes"]):
        for seed in cfg["seeds"]:
            raw, t, _ = scene(index, seed)
            for case, params in cfg["cases"].items():
                key = dict(scene=name, seed=seed, case=case)
                v, labels = generate(raw, modes[1], **params)
                d = v.data
                truth = t[0], t[1][v.landmarks]
                x = initialize(d, "median")
                audit = risk(d, **cfg["risk"])
                a = audit["risk"]
                k = len(a)
                b = int(k * cfg["retention"])
                bad = labels["bad"][v.rows]
                shift = np.linalg.norm(labels["shift"][d.pose], axis=1)
                w = dict(**cfg["design"])
                m = Reliable(d, x, a, **w)
                ids = {
                    "Full": tuple(range(k)),
                    "Uniform": m.uniform(b),
                    "consistency": m.consistency(b),
                    "first_joint": m.greedy(b),
                    "joint": m.greedy(b, safe=True),
                }
                # Original D comparator, same coverage convention.
                ids["D"] = LargeDesign.greedy(m, b)
                if index == 1 and seed == 101:
                    times.extend(prefixes(raw, t, v, a, case))
                    for label, far, penalty, target in [
                        ("far", 0.1, 0, 0.5),
                        ("risk", 0, 0.1, 0.5),
                        ("zero", 0, 0, 0.5),
                        ("strong_far", 0.5, 0.1, 0.5),
                        ("strong_risk", 0.1, 0.5, 0.5),
                        ("target", 0.1, 0.1, 0.8),
                    ]:
                        alt = Reliable(d, x, a, far, penalty, target)
                        ids[label] = alt.greedy(b, safe=True)
                    for label, change in [
                        ("window", dict(window=8.0)),
                        ("unknown", dict(unknown=0.25)),
                        ("deadzone", dict(low=2.5, high=6.0)),
                    ]:
                        other = risk(d, **(cfg["risk"] | change))["risk"]
                        ids[label] = Reliable(d, x, other, **w).greedy(b, safe=True)
                table = pd.DataFrame(
                    dict(
                        **key,
                        **audit,
                        source=v.rows,
                        pose=d.pose,
                        cone=v.landmarks[d.cone],
                        distance=np.linalg.norm(d.obs, axis=1),
                        bad=bad,
                        shift=shift,
                        weight=m.w,
                    )
                )
                for method, selected in ids.items():
                    sel = list(selected)
                    table["pick_" + method] = np.isin(np.arange(k), sel)
                    hubers = (
                        [None, cfg["huber"]]
                        if method in ("Full", "joint", "consistency", "Uniform")
                        else [None]
                    )
                    if seed == 101 and index == 1 and method in ("Full", "joint"):
                        hubers += [1.0, 3.0]
                    for h in hubers:
                        r = solved(d, truth, x, sel, h)
                        results.append(
                            dict(
                                **key,
                                method=method,
                                huber=h or 0,
                                b=len(sel),
                                K=k,
                                L=d.count,
                                mean_risk=a[sel].mean(),
                                bad_share=bad[sel].mean(),
                                mean_distance=table.distance.iloc[sel].mean(),
                                **r,
                            )
                        )
                factors.append(table)
            print(name, seed, flush=True)
    pd.concat(factors).to_csv(out / "factors.csv.gz", index=False)
    pd.DataFrame(results).to_csv(out / "pilot.csv", index=False)
    pd.DataFrame(times).to_csv(out / "prefix.csv", index=False)


if __name__ == "__main__":
    pilot(Path(sys.argv[1]))
