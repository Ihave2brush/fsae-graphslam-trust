"""Frozen Tier 3 synthetic loop. Only the evaluator receives trajectory truth."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from bridge import metrics

from fsae_graphslam.core import apply, initialize, optimize, rotation, unpack, wrap
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.loop import spec, track
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import measurements, modes


def evaluate(out, seed, geometry):
    ticks, p, cones, s = geometry
    raw, t = measurements(
        spec["id"], modes[1], seed, True, ticks, p, cones, np.diff(s), np.diff(ticks)
    )
    v, _ = generate(raw, modes[1])
    start_ids = np.flatnonzero(
        np.linalg.norm(t[1][:, None] - cones[None, :2], axis=2).min(1) < 1e-7
    )
    assert len(start_ids) == 2
    seen = raw.pose[np.isin(raw.cone, start_ids)]
    assert seen.min() == 0
    revisit = seen[s[seen] > 120].min()
    rows = []
    for label, n in (("before", revisit), ("lap", len(ticks))):
        view = prefix(v, n)
        d = view.data
        truth = t[0][:n], t[1][view.landmarks]
        tic = perf_counter()
        x = initialize(d, "median")
        init = perf_counter() - tic
        tic = perf_counter()
        a = risk(d)["risk"]
        risk_s = perf_counter() - tic
        tic = perf_counter()
        m = Reliable(d, x, a)
        build = perf_counter() - tic
        b = m.k // 2
        tic = perf_counter()
        yaw = wrap(np.r_[0, np.cumsum(d.odom[:, 2])])
        xy = np.cumsum(apply(rotation(yaw[:-1]), d.odom[:, :2]), axis=0)
        odom = np.c_[xy, yaw[1:]].ravel()
        odom_time = perf_counter() - tic
        np.testing.assert_allclose(odom, x[: len(odom)])
        estimates = {}

        def methods(m, b):
            return dict(
                Odometry=lambda: [],
                Full=lambda: range(m.k),
                Random=lambda: m.baseline(b, np.random.default_rng([seed, b, 733]), False),
                Uniform=lambda: m.uniform(b),
                D=lambda: LargeDesign.greedy(m, b),
                joint=lambda: m.greedy(b),
            )

        for method, fn in methods(m, b).items():
            tic = perf_counter()
            ids = list(fn())
            select = perf_counter() - tic
            if ids:
                assert len(set(ids)) == (m.k if method == "Full" else b)
                assert len(np.unique(d.cone[ids])) == d.count
                tic = perf_counter()
                y, info = optimize(d, x, ids=ids, huber=2, max_iter=240)
                solve = perf_counter() - tic
            else:
                y = x
                info = {"reason": "odom", "iterations": 0}
                solve = 0
            est, landmarks = unpack(d, y)
            scores = metrics(d, truth, y)
            if not ids:
                scores["map"] = np.nan
            estimates[method] = est
            if ids:
                estimates[method + "_map"] = landmarks
                estimates[method + "_ids"] = np.array(ids)
            initial_time = init if ids else odom_time
            setup = build if method in ("D", "joint") else 0
            risk_time = risk_s if method == "joint" else 0
            rows.append(
                dict(
                    seed=seed,
                    part=label,
                    method=method,
                    K=m.k,
                    b=len(ids),
                    L=d.count,
                    frame=n - 1,
                    station=s[n - 1],
                    init_s=initial_time,
                    design_s=setup,
                    risk_s=risk_time,
                    select_s=select,
                    solve_s=solve,
                    total_s=initial_time + setup + risk_time + select + solve,
                    reason=info["reason"],
                    steps=info["iterations"],
                    end_error=np.linalg.norm(est[-1, :2] - truth[0][-1, :2]),
                    **scores,
                )
            )
            print(seed, label, method, info["reason"], scores["position"], flush=True)
        np.savez_compressed(
            out / f"{seed}-{label}.npz", poses=truth[0], cones=truth[1], **estimates
        )
    return rows


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    # Compile the rank-two kernels outside the holdout timings.
    from bridge import scene

    small, _, _ = scene(0, 101)
    warm = LargeDesign(small, initialize(small))
    warm.greedy(small.count + 1)
    geo = track()
    np.savez_compressed(
        out / "geometry.npz",
        time=geo[0],
        poses=geo[1],
        cones=geo[2],
        station=geo[3],
        large_orange=np.arange(len(geo[2])) < 2,
    )
    seeds = yaml.safe_load(Path("configs/validation.yaml").read_text())["track"]
    rows = []
    for seed in seeds:
        rows.extend(evaluate(out, seed, geo))
    pd.DataFrame(rows).to_csv(out / "raw.csv", index=False)
