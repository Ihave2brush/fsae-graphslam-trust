"""Frozen GN batches. Run from project root with single-thread BLAS."""

import json
import os
from itertools import product
from pathlib import Path

import p1_trust_parallel as pool
import p1_trust_run as run

CFG = json.loads(Path("configs/trust_final.json").read_text())
ROOT = Path("results/runs") / CFG["run"]
FIX = run.PLAN["fixed"]
CAL = CFG["cal"]


def batch(stage):
    if stage == "sweep":
        graphs = run.partition("D1")
        jobs = [(m + "-" + label, m, "GN", p) for m, _, label, p in run.jobs("D2")]
        jobs += [("M5-gamma-1.5", "M5", "GN", dict(FIX, gamma=1.5))]
        names = ["M4", "M5", "M5-CAL"]
    else:
        graphs = list(product(CFG["validation"], run.PLAN["scenarios"], CFG["seeds"]))
        jobs = []
        names = CFG["models"]
    jobs += [(m, m.split("-")[0], "GN", CAL if m == "M5-CAL" else FIX) for m in names]
    return graphs, jobs


if __name__ == "__main__":
    assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("OPENBLAS", "MKL", "OMP"))
    for stage in ("sweep", "holdout"):
        graphs, jobs = batch(stage)
        folder = ROOT / stage
        version = run.version()
        version.pop("commit")
        run.check_or_save(
            folder / "manifest.json", dict(graphs=graphs, jobs=jobs, version=version, config=CFG)
        )
        print(stage, len(graphs), len(jobs), flush=True)
        pool.dispatch(folder, graphs, jobs, CFG["workers"])
        files = {
            str(p.relative_to(folder)): run.digest(p.read_bytes())
            for p in folder.glob("*/*.json.gz")
        }
        assert len(files) == len(graphs) * len(jobs)
        run.check_or_save(folder / "complete.json", files)
