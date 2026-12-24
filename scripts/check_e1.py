import json
from collections import Counter
from pathlib import Path

import numpy as np
from e1 import Design, initialize, micro
from matplotlib import pyplot as plt

folder = Path("results/runs/20261215-e1")
runs = [json.loads(line) for line in (folder / "raw.jsonl").read_text().splitlines()]
assert len(runs) == 12
gaps = []
status = Counter()
for run in runs:
    assert len(run["subsets"]) == 49 and not run["failed"]
    for c in run["comparisons"]:
        picks = c["picks"]
        gaps.append([v["gap"] for v in picks.values()])
        for method in ["SQP", "Clarabel"]:
            v = picks[method]
            status[v["status"]] += 1
            assert abs(v["kkt_gap"]) < 1e-5 and v["violation"] < 1e-6
            assert v["upper"] >= c["optimum"] - 1e-7
            if v["status"] == "optimal_inaccurate":
                _, curve, seed = run["dataset"].split("-")
                d, _ = micro(float(curve), int(seed))
                x = initialize(d)
                x[:3] += run["shift"] * np.array([0, 0.2, np.deg2rad(5)])
                ids, retry = Design(d, x).relax(c["b"], "Clarabel", equilibrate=False)
                print("retry", run["dataset"], c["b"], ids, retry)
                assert list(ids) == v["ids"] and abs(retry["value"] - v["value"]) < 1e-5
print(status)
print("mean gaps", np.mean(gaps, axis=0))
print("max gaps", np.max(gaps, axis=0))
print("mean rank correlation", np.mean([r["ranking"] for r in runs], axis=0))
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.8), layout="constrained")
ax.barh(list(picks), np.maximum(np.mean(gaps, axis=0), 0), color="#147969")
ax.set_xlabel("Mean log determinant gap to exact optimum")
ax.set_title("60 paired designs per method")
rho = np.mean([r["spearman"] for r in runs], axis=0)
bx.imshow(rho, cmap="RdBu", vmin=-1, vmax=1)
for i, j in np.ndindex(3, 3):
    bx.text(
        j,
        i,
        f"{rho[i, j]:.3f}",
        ha="center",
        va="center",
        color="white" if abs(rho[i, j]) > 0.55 else "black",
    )
bx.set_xticks(range(3), ["Position", "Heading", "Map"])
bx.set_yticks(range(3), ["D (max)", "A (min)", "E (max)"])
bx.set_title("Mean Spearman ρ with RMSE\n49 subsets per case")
fig.suptitle("E1   |   2 geometries × 3 seeds × 2 initializations   |   20261215-e1")
fig.savefig(folder / "summary.png", dpi=150)
