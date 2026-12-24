"""Visualize E6 development and independent outcomes without mixing samples."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
rates = pd.read_csv(out.with_name(out.name.removesuffix("-e65") + "-e61") / "raw.csv.gz")
gates = pd.read_csv(out / "final.csv")
gates = gates[gates.status == "full"]
band = pd.read_csv(out / "bands.csv")
fig, ax = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
colors = ["#214362", "#13816e", "#c35530"]
for h, label, color in [(0, "L2", colors[2]), (2, "Huber 2", colors[0])]:
    x = rates[rates.huber == h].groupby("rate").position.mean()
    ax[0, 0].plot(100 * x.index, x * 100, "o-", color=color, label=label)
ax[0, 0].set(
    yscale="log",
    xlabel="Target swap rate (%)",
    ylabel="Position RMSE (cm, log)",
    title="E6.1   /   Full graph, development",
)
ax[0, 0].legend()
cases = ["clean", "isolated", "burst", "nearest", "dropout", "drift", "mixed"]
ax[0, 1].set(title="E6.5   /   Position, all observations after gate", ylabel="Position RMSE (cm)")
for a, metric in [(ax[0, 1], "position"), (ax[1, 0], "map")]:
    for i, kind in enumerate(["none", "soft", "hard"]):
        y = gates[gates.gate == kind].set_index("case").loc[cases, metric]
        a.bar(np.arange(len(cases)) + (i - 1) * 0.26, y * 100, 0.25, label=kind, color=colors[i])
    a.set_xticks(np.arange(len(cases)), cases[:-1] + ["mixed (7 of 9)"], rotation=25)
    a.legend(ncol=3)
ax[1, 0].set(title="E6.5   /   Map, all observations after gate", ylabel="Map RMSE (cm)")
a = ax[1, 1]
for name, color in zip(["Uniform", "Strat", "v2"], colors, strict=True):
    t = band.query("gate=='none' and method==@name and lower_m==15")
    y = t.groupby("rate").rmse.mean()
    a.plot(y.index, y * 100, "o-", label=name, color=color)
a.set(
    title="E6.5   /   Far band, no gate",
    xlabel="Observations retained (%)",
    ylabel="Mean 15–20 m band RMSE (cm)",
)
a.legend()
for a in ax.flat:
    a.grid(axis="y", alpha=0.2)
    a.set_axisbelow(True)
    a.spines[["right", "top"]].set_visible(False)
fig.savefig(out / "overview.png", dpi=140)
