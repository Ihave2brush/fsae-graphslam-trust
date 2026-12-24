"""Independently check saved map coordinates and plot the change after step 240."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from drive_replay import CASES, OUT, lap


def main():
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    colors = ["#075985", "#0284c7", "#22a6a1", "#a93420", "#de6817", "#85357c"]
    for j, (scene, seed) in enumerate(CASES):
        raw = json.loads((OUT / f"{scene}-{seed}.json").read_bytes())
        truth = lap(scene, seed).truth[1][raw["landmarks"]]
        assert truth.shape == (280, 2) and raw["verified_rows"] == 241
        for row in raw["summary"]:
            m = np.array(raw["states"][str(row["i"])][-560:]).reshape(-1, 2)
            error = 100 * np.sqrt(np.sum((m - truth) ** 2) / 280)
            assert abs(error - row["map_cm"]) < 1e-10
        a, b, c, d = raw["summary"]
        assert a["i"] == 240 and c["reason"] == "step"
        t = pd.DataFrame(raw["trace"]).iloc[240:]
        label = f"{scene.title()} {seed}"
        left.barh(j, c["map_cm"], color=colors[j])
        left.text(c["map_cm"] + 0.8, j, f"{c['map_cm']:.2f}", va="center")
        delta = (t.map_cm - a["map_cm"]) * 10
        right.plot(t.i, delta, color=colors[j], lw=2, label=label)
        right.scatter(c["i"], c["delta_mm"], s=30, color=colors[j])
        print(label, c["i"], c["delta_mm"], delta.abs().max())
    left.set(
        yticks=range(6),
        yticklabels=[f"{s.title()} {n}" for s, n in CASES],
        xlim=(0, 69),
        title="Map error at convergence",
        xlabel="Map RMSE (cm)",
    )
    left.invert_yaxis()
    right.set(
        title="Change relative to iteration 240",
        xlabel="GN iteration",
        ylabel="Change in map RMSE (mm)",
        xlim=(230, 830),
        xticks=[240, 400, 500, 600, 700, 800],
    )
    right.grid(alpha=0.2)
    right.legend(frameon=False, fontsize=8, loc="upper right")
    for ax in [left, right]:
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "comparison.pdf")
    fig.savefig(OUT / "comparison.png", dpi=160)


if __name__ == "__main__":
    main()
