"""E4.2 discovery only, condition on the same full candidate initial state."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from bridge import metrics, scene

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.observations import generate
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes

cfg = yaml.safe_load(Path("configs/development.yaml").read_text())


def solved(d, t, x, ids, h=None):
    y, info = optimize(d, x, ids=ids, huber=h)
    return dict(reason=info["reason"], steps=info["iterations"], **metrics(d, t, y))


def contributions(out, index=1, seed=101, cases=None):
    d0, t, _ = scene(index, seed)
    for case, params in (cases or cfg["cases"]).items():
        v, audit = generate(d0, modes[1], **params)
        d = v.data
        truth = t[0], t[1][v.landmarks]
        x = initialize(d, "median")
        a = risk(d, **cfg["risk"])
        model = Reliable(d, x, a["risk"], **cfg["design"])
        ids = np.arange(model.k)
        base = solved(d, truth, x, ids)
        assert base["reason"] in ("step", "gradient")
        inv = np.linalg.inv(model.matrix(ids).toarray())
        c = model.columns
        mat = model.local @ inv[c[:, :, None], c[:, None, :]] @ model.local.transpose(0, 2, 1)
        sign, drop = np.linalg.slogdet(np.eye(2) - mat)
        rows = []
        count = np.zeros(d.count, int)
        for level, groups in [
            ("obs", ([i] for i in ids)),
            ("frame", (np.flatnonzero(d.pose == i) for i in np.unique(d.pose))),
        ]:
            for group in groups:
                k = group[0]
                keep = np.delete(ids, group)
                count[d.cone[k]] += int(level == "obs")
                row = dict(
                    case=case,
                    level=level,
                    frame=d.pose[k],
                    source=v.rows[k],
                    size=len(group),
                    shift=np.linalg.norm(audit["shift"][d.pose[k]]),
                    bad=audit["bad"][v.rows[group]].any(),
                    risk=np.mean(a["risk"][group]),
                )
                if level == "obs":
                    row.update(
                        cone=d.cone[k],
                        distance=np.linalg.norm(d.obs[k]),
                        angle=np.arctan2(d.obs[k, 1], d.obs[k, 0]),
                        seen=count[d.cone[k]],
                        consistency=a["median"][k],
                        D=-drop[k] if sign[k] > 0 else np.nan,
                    )
                if len(np.unique(d.cone[keep])) < d.count:
                    row["reason"] = "coverage"
                    row["lost"] = str(np.setdiff1d(np.arange(d.count), d.cone[keep]).tolist())
                else:
                    result = solved(d, truth, x, keep)
                    row["reason"] = result["reason"]
                    if row["reason"] in ("step", "gradient"):
                        for key in ("position", "heading", "map"):
                            row[key] = base[key] - result[key]
                    if level == "frame" and row["shift"] > 0:
                        from fsae_graphslam.observations import subset

                        reduced = subset(d, keep, len(d.time_s), d.obs, d.R)
                        y = initialize(reduced.data, "median")
                        r = solved(
                            reduced.data,
                            (truth[0], truth[1][reduced.landmarks]),
                            y,
                            np.arange(len(keep)),
                        )
                        row["rebuilt_reason"] = r["reason"]
                        row["rebuilt_position"] = base["position"] - r["position"]
                rows.append(row)
        pd.DataFrame(rows).to_csv(out / f"remove-{case}.csv.gz", index=False)
        print(index, seed, case, base, len(rows), flush=True)


if __name__ == "__main__":
    contributions(Path(sys.argv[1]))
