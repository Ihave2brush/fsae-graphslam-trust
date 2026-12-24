"""E4.1 paired outcomes and Pareto sets on jointly observed samples."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from bridge import scene
from diagnose import cfg

from fsae_graphslam.observations import generate
from fsae_graphslam.reliable import risk
from fsae_graphslam.simulation import modes


def detection(out):
    config = yaml.safe_load(Path("configs/validation.yaml").read_text())
    records = []
    for i, name in enumerate(cfg["scenes"]):
        for seed in config["seeds"]:
            raw, _, _ = scene(i, seed)
            for case, params in config["cases"].items():
                v, labels = generate(raw, modes[1], **params)
                d = v.data
                a = risk(d)
                shifted = np.linalg.norm(labels["shift"][d.pose], axis=1) > 0
                bad = labels["bad"][v.rows] | shifted
                far = np.linalg.norm(d.obs, axis=1) > 12
                for level in ("obs", "frame"):
                    idx = (
                        np.arange(len(far))
                        if level == "obs"
                        else np.unique(d.pose, return_index=True)[1]
                    )
                    score = a["risk"] if level == "obs" else a["frame"]
                    known = np.isfinite(a["individual"] if level == "obs" else score)
                    for label in (True, False):
                        for region in ["near", "far"] if level == "obs" else ["all"]:
                            mask = (bad if level == "obs" else shifted) == label
                            if region != "all":
                                mask &= far == (region == "far")
                            pick = idx[mask[idx]]
                            records.append(
                                dict(
                                    scene=name,
                                    seed=seed,
                                    case=case,
                                    level=level,
                                    injected=label,
                                    region=region,
                                    n=len(pick),
                                    unknown=(~known[pick]).sum(),
                                    marked=((score[pick] > 0.5) & known[pick]).sum(),
                                )
                            )
    pd.DataFrame(records).to_csv(out / "detection.csv", index=False)


def report(batch, prefix):
    b = pd.read_csv(batch / "raw.csv")
    p = pd.read_csv(prefix / "raw.csv")
    keys = ["scene", "case", "seed"]
    groups = ["method", "rate"]
    for table, path in [(b, batch), (p, prefix)]:
        table[~table.reason.isin(["step", "gradient"])].to_csv(path / "exceptions.csv", index=False)
    p["actual"] = p.b / p.K
    p.groupby(["scene", "case", "method", "rate", "warm", "floor", "reason"], dropna=False).agg(
        rows=("frame", "size"),
        valid=("look", "count"),
        mean_m=("look", "mean"),
        actual=("actual", "mean"),
    ).to_csv(prefix / "warm.csv")
    p = p[p.method.notna() & (p.floor == False)].copy()  # noqa: E712
    b = b[(b.huber == 2) & (b.rate > 0) & b.method.isin(p.method.unique())]
    assert len(b) == 90 * 36 and b.groupby(keys).size().eq(36).all()
    success = ["step", "gradient"]
    b = b[b.reason.isin(success)]
    b = b[b.groupby(keys).method.transform("size") == 36]
    p = p[p.reason.isin(success) & p.look.notna()]
    wide = p.pivot(index=keys + ["frame"], columns=groups, values="look")
    assert wide.shape[1] == 36
    common = wide.dropna()
    look = common.groupby(keys).mean().stack(groups, future_stack=True).rename("look").reset_index()
    joined = b.merge(look, on=keys + groups, validate="one_to_one")
    assert len(joined) > 0 and joined.groupby(keys).size().eq(36).all()
    joined.to_csv(batch / "common.csv", index=False)
    stats = joined.groupby(groups)[["position", "heading", "map", "look"]].mean()
    z = stats.to_numpy() * [1, 1, 1, -1]
    stats["pareto"] = [not np.any((z <= r).all(1) & (z < r).any(1)) for r in z]
    stats.to_csv(batch / "pareto.csv")
    print("common frames", len(common), "graphs", len(joined) // 36)
    print(stats[stats.pareto].round(5))
    detection(batch)


if __name__ == "__main__":
    report(Path(sys.argv[1]), Path(sys.argv[2]))
