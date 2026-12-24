"""Effect of removing newly arrived observations at scheduled E4.2 checkpoints."""

import sys
from pathlib import Path

import numpy as np
from bridge import scene
from diagnose import cfg
from phases import run
from timeline import evaluate, geometry

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.simulation import modes


def checkpoint(args):
    i, s, c = args
    raw, t, meta = scene(i, s)
    geo = geometry(raw, t, meta, i)
    v, _ = generate(raw, modes[1], **cfg["cases"][c])
    rows = []
    for f in sorted(set(range(5, len(raw.time_s), 5)) | {len(raw.time_s) - 1}):
        u = prefix(v, f + 1)
        if u is None:
            continue
        d = u.data
        x = initialize(d, "median")
        all_ids = np.arange(len(d.obs))
        y, info = optimize(d, x)
        assert info["reason"] in ("step", "gradient")
        ref = evaluate(raw, t, geo, u, f, y)["look"]
        arriving = np.flatnonzero(d.pose == f)
        if not len(arriving):
            continue
        for group in [*([j] for j in arriving), arriving]:
            keep = np.delete(all_ids, group)
            rec = dict(
                scene=cfg["scenes"][i],
                seed=s,
                case=c,
                frame=f,
                level="frame" if isinstance(group, np.ndarray) else "obs",
                source=u.rows[group[0]],
                base=ref,
            )
            if np.unique(d.cone[keep]).size < d.count:
                rec.update(reason="coverage")
            else:
                y, info = optimize(d, x, ids=keep)
                rec.update(reason=info["reason"], steps=info["iterations"])
                if info["reason"] in ("step", "gradient"):
                    rec["delta"] = evaluate(raw, t, geo, u, f, y)["look"] - ref
            rows.append(rec)
    return rows


if __name__ == "__main__":
    seeds = {"dev": cfg["seeds"], "validation": [307, 311, 313]}[sys.argv[2]]
    jobs = [(i, s, c) for i in range(3) for s in seeds for c in cfg["cases"]]
    run(Path(sys.argv[1]), jobs, checkpoint)
