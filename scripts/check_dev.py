"""Separate convergence retries and fixed-seed forward-distance ablation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from bridge import metrics, scene
from dev_pilot import ahead
from diagnose import cfg

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes


def check(out):
    pilot = out.parent / "20261216-dev-pilot"
    p = pd.read_csv(pilot / "pilot.csv")
    factors = pd.read_csv(pilot / "factors.csv.gz", low_memory=False)
    retried = []
    for row in p[p.reason == "limit"].itertuples():
        raw, t, _ = scene(cfg["scenes"].index(row.scene), row.seed)
        v, _ = generate(raw, modes[1], **cfg["cases"][row.case])
        d = v.data
        sub = factors[
            (factors.scene == row.scene) & (factors.seed == row.seed) & (factors.case == row.case)
        ]
        assert np.array_equal(sub.source, v.rows)
        ids = np.flatnonzero(sub["pick_" + row.method].to_numpy())
        y, info = optimize(d, initialize(d, "median"), ids=ids, huber=row.huber, max_iter=240)
        retried.append(
            dict(
                scene=row.scene,
                seed=row.seed,
                case=row.case,
                method=row.method,
                huber=row.huber,
                steps=info["iterations"],
                reason=info["reason"],
                **metrics(d, (t[0], t[1][v.landmarks]), y),
            )
        )
    pd.DataFrame(retried).to_csv(out / "retried.csv", index=False)
    raw, t, _ = scene(1, 101)
    records = []
    for case, params in cfg["cases"].items():
        v, _ = generate(raw, modes[1], **params)
        a = risk(v.data, **cfg["risk"])["risk"]
        for frame in range(5, len(raw.time_s), 5):
            u = prefix(v, frame + 1)
            d = u.data
            k = len(d.obs)
            b = k // 2
            if b < d.count:
                continue
            x = initialize(d, "median")
            for label, far, penalty, safe in [
                ("first0", 0, 0, False),
                ("firstF", 0.1, 0, False),
                ("firstFR", 0.1, 0.1, False),
                ("safe0", 0, 0, True),
                ("safeF", 0.1, 0, True),
                ("safeFR", 0.1, 0.1, True),
            ]:
                model = Reliable(d, x, a[:k], far, penalty)
                ids = list(model.greedy(b, safe=safe))
                y, info = optimize(d, x, ids=ids)
                c = np.zeros(d.count)
                np.maximum.at(c, d.cone[ids], model.w[ids])
                r = dict(
                    case=case,
                    frame=frame,
                    method=label,
                    reason=info["reason"],
                    deficit=model.deficit(c).mean(),
                    selected_far=(np.linalg.norm(d.obs[ids], axis=1) > 12).mean(),
                    placeholder_score=(a[:k][ids] == 0.5).mean(),
                )
                if info["reason"] in ("step", "gradient"):
                    r.update(ahead(raw, t, u, y, frame))
                records.append(r)
    df = pd.DataFrame(records)
    df.to_csv(out / "ablation.csv", index=False)
    print(df.reason.value_counts())
    print(df.groupby("method")[["deficit", "selected_far", "look"]].mean())
    print(df.groupby(["case", "method"]).look.mean().unstack().round(2))
    print(pd.DataFrame(retried))
    print("hubers: successful only")
    print(p[p.reason == "step"].groupby(["method", "huber"]).position.agg(["size", "mean"]))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
