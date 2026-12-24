"""Paired development and validation runs. Fresh outputs only."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from bridge import metrics, scene
from diagnose import cfg

from fsae_graphslam.core import initialize, optimize, unpack
from fsae_graphslam.observations import generate
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes


def solve(d, truth, x, ids, h):
    start = perf_counter()
    y, info = optimize(d, x, ids=ids, huber=h or None, max_iter=240)
    elapsed = perf_counter() - start
    pos, cones = unpack(d, y)
    # Signed radial map error relative to the known evaluation poses.
    ray = truth[1][d.cone] - truth[0][d.pose, :2]
    radial = ((cones - truth[1])[d.cone] * ray).sum(1) / np.linalg.norm(ray, axis=1)
    return dict(
        huber=h,
        steps=info["iterations"],
        reason=info["reason"],
        solve_s=elapsed,
        radial=radial.mean(),
        **metrics(d, truth, y),
    )


def job(args):
    i, seed, case = args
    raw, t, _ = scene(i, seed)
    v, audit = generate(raw, modes[1], **cfg["cases"][case])
    truth = t[0], t[1][v.landmarks]
    d = v.data
    x = initialize(d, "median")
    a = risk(d, **cfg["risk"])["risk"]
    m = Reliable(d, x, a)
    b = m.k // 2
    key = dict(scene=cfg["scenes"][i], seed=seed, case=case)
    rows = []
    for label, ids in dict(
        Full=range(m.k),
        legacy=m.consistency(b),
        spread=m.consistency(b, spread=True),
        first=m.greedy(b),
        safe=m.greedy(b, safe=True),
        start=m.greedy(b, protect_start=True),
    ).items():
        ids = list(ids)
        assert len(set(ids)) == (m.k if label == "Full" else b)
        assert np.unique(d.cone[ids]).size == d.count
        for h in (0, 2):
            rows.append(
                dict(
                    **key,
                    method=label,
                    start=sum(d.pose[ids] == 0),
                    late=sum(d.pose[ids] > d.pose.max() / 2),
                    **solve(d, truth, x, ids, h),
                )
            )
    if case == "clean":
        for h in (0, 2):
            rows.append(
                dict(
                    **key,
                    method="legacy_R",
                    **solve(raw, t, initialize(raw, "median"), list(range(m.k)), h),
                )
            )
    return rows


def run(out, jobs, worker):
    out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(10) as pool:
        rows = [r for batch in pool.map(worker, jobs) for r in batch]
    df = pd.DataFrame(rows)
    df.to_csv(out / "raw.csv", index=False)
    print(df.reason.value_counts(), df.steps.max() if "steps" in df else "", flush=True)
    return df


if __name__ == "__main__":
    jobs = [(i, s, c) for i in range(3) for s in cfg["seeds"] for c in cfg["cases"]]
    path = Path(sys.argv[1])
    df = run(path, jobs, job)
    old = pd.read_csv(path.parent / "20261216-dev-pilot/pilot.csv")
    for new, prev in [
        ("Full", "Full"),
        ("legacy", "consistency"),
        ("safe", "joint"),
        ("first", "first_joint"),
    ]:
        keys = ["scene", "seed", "case", "huber"]
        ref = old[
            (old.method == prev) & old.huber.isin([0, 2]) & old.reason.isin(["step", "gradient"])
        ]
        paired = ref.merge(df[df.method == new], on=keys, validate="one_to_one")
        assert len(paired) == len(ref)
        for col in ("position", "heading", "map"):
            np.testing.assert_allclose(paired[col + "_x"], paired[col + "_y"], atol=1e-9)
    print("paired replay passed")
