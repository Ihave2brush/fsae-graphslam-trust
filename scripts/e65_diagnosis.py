"""Post-hoc convergence diagnostic only. Never replace the frozen run."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from bridge import metrics
from e6 import C, execute, inject, panel
from e65 import F
from scipy.sparse.linalg import spsolve

from fsae_graphslam.core import (
    apply,
    huber_terms,
    initialize,
    linearize,
    optimize,
    rotation,
    unpack,
)
from fsae_graphslam.gate import gate
from fsae_graphslam.observations import nominal, prefix
from fsae_graphslam.simulation import modes


def retry(row):
    params = F["cases"][row.case]
    data = panel(C["scenes"].index(row.scene), row.seed, params.get("noise"))
    raw, t, _, v = data
    d, _, _ = inject(
        data,
        params.get("rate", 0),
        params.get("mode", "adjacent_same_side"),
        params.get("minimum", 0),
        params.get("burst", 1),
    )
    u = prefix(replace(v, data=d), len(raw.time_s))
    g, keep, _, _ = gate(u.data, row.gate, **(C["gate"] | F["gates"][row.gate]))
    mask = np.unpackbits(np.frombuffer(bytes.fromhex(row.mask), dtype=np.uint8))[: len(d.obs)]
    ids = np.flatnonzero(mask[keep])
    assert len(ids) == row.b
    x = initialize(g, "median")
    y, info = optimize(g, x, ids=ids, huber=C["huber"], max_iter=960)
    assert info["reason"] == "limit"
    cut = 3 * len(g.odom)
    r, J = linearize(g, y, ids)
    cost, w = huber_terms(r, cut, C["huber"])
    s = np.r_[np.ones(cut), np.sqrt(w).repeat(2)]
    A = J.multiply(s[:, None]).tocsr()
    step = spsolve((A.T @ A).tocsc(), -A.T @ (s * r))
    j = int(np.argmax(np.abs(step[cut:])) // 2)
    idx = np.flatnonzero(g.cone[ids] == j)
    rows = ids[idx]
    truth = (t[0], t[1][u.landmarks])
    p, m = unpack(g, y)
    f = g.pose[rows]
    points = p[f, :2] + apply(rotation(p[f, 2]), g.obs[rows])
    assert len(rows) == 2
    key = dict(gate=row.gate, method=row.method, rate=row.rate)
    trace = [
        dict(**key, k=k, cost=c, gradient=grad) for k, (c, grad, _) in enumerate(info["history"])
    ]
    obs = [
        dict(
            **key,
            frame=i,
            source=raw.cone[u.rows[keep[a]]],
            reported=u.landmarks[j],
            weight=w[b],
            sigma_x=np.sqrt(g.R[a, 0, 0]),
            sigma_y=np.sqrt(g.R[a, 1, 1]),
            norm=2 / w[b] if w[b] < 1 else np.linalg.norm(r[cut:].reshape(-1, 2)[b]),
        )
        for i, a, b in zip(f, rows, idx, strict=True)
    ]
    # Post-hoc restart of the slow block only, using measured data.
    z, _ = optimize(g, x, ids=ids, huber=C["huber"], max_iter=60)
    poses, landmarks = unpack(g, z)
    a = rows[np.argmin(np.linalg.det(g.R[rows]))]
    i = g.pose[a]
    trial = z.copy()
    trial[cut + 2 * j : cut + 2 * j + 2] = poses[i, :2] + rotation(poses[i, 2]) @ g.obs[a]
    sol, out = optimize(g, trial, ids=ids, huber=C["huber"], max_iter=900)
    final = out["history"][-1][0]
    rec = dict(
        **key,
        cone=u.landmarks[j],
        gap=np.linalg.norm(points[0] - points[1]),
        step=np.max(abs(step)),
        pose_step=np.max(abs(step[:cut])),
        other_step=np.max(abs(np.delete(step[cut:].reshape(-1, 2), j, axis=0))),
        cost960=cost,
        reason=out["reason"],
        steps=out["iterations"] + 60,
        final=final,
        cone_move=np.linalg.norm(unpack(g, sol)[1][j] - m[j]),
        **metrics(g, truth, sol),
        **{"limit_" + k: v for k, v in metrics(g, truth, y).items()},
    )
    controls = []
    if row.method == "Full" and row.gate == "none":

        def check(label, h, initial=None, limit=960, loss=2):
            answer, b = optimize(
                h,
                initialize(h, "median") if initial is None else initial,
                huber=loss,
                max_iter=limit,
            )
            controls.append(
                dict(
                    label=label,
                    steps=b["iterations"],
                    reason=b["reason"],
                    cost=b["history"][-1][0],
                    **metrics(h, truth, answer),
                )
            )

        check("extended", g, x, 10000)
        check("L2", g, x, loss=None)
        check("correct_ids", replace(g, cone=np.argsort(u.landmarks)[raw.cone[u.rows]]))
        clean = raw.obs[u.rows]
        for label, sel in [("no_drift", np.ones(len(g.obs), bool)), ("no_drift_pair", g.cone == j)]:
            values = g.obs.copy()
            values[sel] = clean[sel]
            check(label, replace(g, obs=values, R=nominal(values, modes[1])))
        all_data = panel(C["scenes"].index(row.scene), row.seed, params["noise"] | {"drop": 0})[-1]
        complete = all_data.data
        cone = np.argsort(u.landmarks)[all_data.landmarks[complete.cone]]
        cone[u.rows] = g.cone
        full = replace(complete, cone=cone)
        check("restore_all_missing", full)
        missing = np.flatnonzero(
            (raw.cone == u.landmarks[j]) & ~np.isin(np.arange(len(raw.obs)), u.rows)
        )
        assert raw.pose[missing].tolist() == [0]
        ii = np.sort(np.r_[u.rows, missing])
        check(
            "restore_frame0_pair_cone",
            replace(full, **{k: getattr(full, k)[ii] for k in ("cone", "pose", "obs", "R")}),
        )
    return dict(raw=[rec], trace=trace, pair=obs, controls=controls)


if __name__ == "__main__":
    from types import SimpleNamespace

    root = Path("results/runs")
    d = pd.read_csv(root / "20261216-e65/raw.csv.gz", dtype={"mask": str})
    failed = pd.read_csv(root / "20261216-e65-retry/raw.csv.gz").query("reason=='limit'")
    keys = ["case", "scene", "seed", "gate", "method", "rate"]
    rows = d[d["last"].eq(True) & d.status.isin(["full", "strict"]) & d.reason.eq("limit")].merge(
        failed[keys], on=keys, validate="one_to_one"
    )
    assert len(rows) == len(failed) == 33
    assert rows[keys[:3]].drop_duplicates().values.tolist() == [["mixed", "straight", 601]]
    execute(Path(sys.argv[1]), retry, [SimpleNamespace(**r) for r in rows.to_dict("records")])
