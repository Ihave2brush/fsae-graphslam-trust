"""Validate paired E0 records and summarize per-case median times."""

import json
from pathlib import Path

import numpy as np
import yaml
from matplotlib import pyplot as plt

folder = Path("results/runs/20261216-e0")
cfg = yaml.safe_load(Path("configs/e0.yaml").read_text())
rows = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
budget, stress, size = (
    [r for r in rows if r["group"] == key] for key in ["budget", "stress", "size"]
)
assert (len(budget), len(stress), len(size)) == (30, 90, 5)
assert [r["n"] for r in size] == cfg["sizes"]
assert len({(r["dataset"], r["fraction"]) for r in budget}) == 30
assert len({(r["dataset"], r["noise"], r["level"]) for r in stress}) == 90
methods = list(rows[0]["records"])


def ms(r, m):
    return np.median([v["seconds"] for v in r["records"][m]]) * 1000


def passed(r, m):
    return all(v["pass"] for v in r["records"][m])


fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
common = [r for r in rows if r["n"] <= 151]
for r in rows:
    if r["group"] != "size":
        assert r["n"] == (30 if r["group"] == "stress" else 151)
    assert len(r["ids"]) == max(r["L"], round(r["fraction"] * r["K"]))
    assert len(set(r["ids"])) == len(r["ids"]) >= r["L"]
    assert len(r["records"]) == (6 if r["n"] <= 151 else 2)
    for m, results in r["records"].items():
        assert len(results) == (1 if r["group"] == "stress" else cfg["repeats"])
        if not passed(r, m):
            print("failure", r["index"], m, results[0]["reason"])
for m in methods:
    times = [ms(r, m) for r in budget]
    results = [r["records"][m][0] for r in budget]
    print(
        m,
        "pass",
        sum(passed(r, m) for r in common),
        "/",
        len(common),
        "median / p90 ms",
        np.percentile(times, [50, 90]),
        "mean RMSE",
        np.mean([v["rmse"] for v in results], axis=0),
        "median gradient",
        np.median([v["grad"] for v in results]),
    )
    medians = [
        np.median([ms(r, m) for r in budget if r["fraction"] == f]) for f in cfg["fractions"]
    ]
    axes[0, 0].plot(range(5), medians, "o-", label=m)
    trace = stress[29]["records"][m][0]["history"]
    if m.startswith("GTSAM"):
        # GTSAM hooks only report post-step cost. Same initial state and objective.
        trace = [stress[29]["records"]["GN"][0]["history"][0], *trace]
    axes[0, 1].plot(range(len(trace)), trace, ".-", label=m)
    if m in ("GN", "LM"):
        axes[1, 0].plot(cfg["sizes"], [ms(r, m) for r in size], "o-", label=m)
for r in size:
    print("poses", r["n"], "GN/LM ms", ms(r, "GN"), ms(r, "LM"), "linear", r["linear"])
    for kind in ["dense", "sparse"]:
        assert r["linear"][kind + "_residual"] < 1e-6
ax = axes[0, 0]
ax.set_xticks(range(5), ["100%", "75%", "50%", "25%", "Min"])
ax.set(title="151 poses  /  median solver time (ms)", yscale="log")
ax.legend(ncol=2, fontsize=8)
axes[0, 1].set(
    title="Stress L5, 3× noise, seed 11  /  cost",
    xlabel="Recorded step or evaluation",
    yscale="log",
)
axes[1, 0].set(title="Full graphs  /  median solver time (ms)", xlabel="Poses", yscale="log")
axes[1, 0].legend()
ax = axes[1, 1]
grid = np.array(
    [
        [
            sum(passed(r, "GN") for r in stress if r["noise"] == noise and r["level"] == level)
            for noise in cfg["noise"]
        ]
        for level in range(6)
    ]
)
ax.imshow(grid, cmap="Blues", vmin=0, vmax=4, aspect="auto")
for i, j in np.ndindex(grid.shape):
    ax.text(
        j,
        i,
        f"{grid[i, j]}/3",
        ha="center",
        va="center",
        color="white" if grid[i, j] > 2 else "black",
    )
ax.set_xticks(range(5), cfg["noise"])
ax.set(title="GN  /  passed seeds", xlabel="Noise multiplier", ylabel="Offset level")
fig.suptitle("E0   |   P1 solver comparison   •   20261216-e0")
fig.savefig(folder / "comparison.png", dpi=150)
