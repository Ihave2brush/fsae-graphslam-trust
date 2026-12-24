"""Verify the complete run, including failed handoffs and per-lap timing replays."""

import gzip
import json

import numpy as np
import pandas as pd
from drive_run import CASES, JOBS, LOC, MAP, ROOT, run


def verify():
    for folder, n in [(ROOT / "sweep", 1368), (ROOT / "holdout", 600), (MAP, 120)]:
        hashes = json.loads((folder / "complete.json").read_bytes())
        assert len(hashes) == n and len(pd.read_csv(folder / "endpoints.csv")) == n
        for fn, h in hashes.items():
            assert run.digest((folder / fn).read_bytes()) == h
    data = pd.read_csv(MAP / "endpoints.csv")
    inventory = []
    for scene, seed, index in CASES:
        model = JOBS[index][0]
        dest = LOC / f"{scene}_{seed}_{model}"
        item = json.load(gzip.open(dest / "estimate.json.gz"))
        timing = json.loads((dest / "timing.json").read_bytes())
        valid = (
            data[(data.scene == scene) & (data.seed == seed) & (data.model == model)]
            .map_cm.notna()
            .item()
        )
        status = "complete" if valid else "mapping_failed"
        assert timing["status"] == item["status"] == status
        prev = None
        for lap in range(2, 11):
            row = dict(scene=scene, seed=seed, model=model, lap=lap, status=status)
            if valid:
                b = json.load(gzip.open(dest / f"{lap}-bench.json.gz"))
                a = json.load(gzip.open(dest / f"{lap}-solve.json.gz"))
                assert a["lap"] == b["lap"] == lap
                assert a["hash"] == b["hash"] == run.digest(run.encode(a["rows"]))
                assert a["input"] == b["input"] and a["seal"] == b["seal"]
                assert a["ms"] == np.median(b["trials"]) and len(b["trials"]) == 3
                if prev:
                    assert prev["end"] == a["start"] and prev["seal"] == a["seal"]
                    assert prev["input"] != a["input"]
                prev = a
                assert np.isclose(a["pos_cm"], np.sqrt(np.mean(np.square(a["position_cm"]))))
                row.update(
                    updates=len(a["rows"]), failed=a["failed"], ms=a["ms"], pos_cm=a["pos_cm"]
                )
            inventory.append(row)
    frame = pd.DataFrame(inventory)
    assert len(frame) == 243
    frame.to_csv(LOC / "inventory.csv", index=False)
    print(
        frame.groupby(["model", "status"]).agg({"lap": "size", "updates": "sum", "failed": "sum"})
    )
    print("All 2,088 map seals, 27 handoffs and available nine-lap traces verified.")


if __name__ == "__main__":
    verify()


def cohorts():
    old = pd.read_csv(ROOT.parent / "20261218-trust-cal-full/combined/endpoints.csv")
    new = pd.read_csv(ROOT / "holdout/endpoints.csv")
    old = old[(old.method == "GN") & old.model.isin(new.model) & old.track.isin(new.track)]
    pieces = []
    for cohort, d in [("original", old), ("unseen", new)]:
        assert len(d) == (1000 if cohort == "original" else 600)
        for scene, a in [("all", d), *d.groupby("scene")]:
            keep = a.groupby(["track", "scene", "seed"]).map_cm.transform("count") == 5
            totals = a.groupby("model").map_cm.agg(["count", "size"])
            stats = (
                a[keep]
                .groupby("model")
                .agg(
                    common=("map_cm", "size"),
                    map_cm=("map_cm", "mean"),
                    pos_cm=("pos_cm", "mean"),
                    median_cm=("map_cm", "median"),
                )
            )
            pieces.append(totals.join(stats).assign(cohort=cohort, scene=scene))
    pd.concat(pieces).to_csv(ROOT / "holdout/cohorts.csv")


if __name__ == "__main__":
    cohorts()
