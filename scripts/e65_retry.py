"""Post-hoc convergence diagnostic only. Never replace the frozen run."""

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from bridge import metrics
from e6 import C, execute, good, inject, panel
from e65 import F

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.gate import gate
from fsae_graphslam.observations import prefix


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
    result = metrics(g, (t[0], t[1][u.landmarks]), y) if info["reason"] in good else {}
    return dict(
        raw=[
            dict(
                case=row.case,
                scene=row.scene,
                seed=row.seed,
                gate=row.gate,
                method=row.method,
                rate=row.rate,
                reason=info["reason"],
                steps=info["iterations"],
                **result,
            )
        ]
    )


if __name__ == "__main__":
    from types import SimpleNamespace

    d = pd.read_csv(Path(sys.argv[1]) / "raw.csv.gz", dtype={"mask": str})
    failures = d[d["last"].eq(True) & d.status.isin(["full", "strict"]) & d.reason.eq("limit")]
    execute(Path(sys.argv[2]), retry, [SimpleNamespace(**r) for r in failures.to_dict("records")])
