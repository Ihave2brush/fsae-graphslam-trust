"""Development plots and paired summaries. Bootstrap resamples whole seeds."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out = Path(sys.argv[1])
pilot = out.parent / "20261216-dev-pilot"
p = pd.read_csv(pilot / "pilot.csv")
a = pd.read_csv(pilot / "factors.csv.gz")
t = pd.read_csv(pilot / "prefix.csv")
rem = pd.concat(
    [pd.read_csv(path) for path in sorted((out.parent / "20261216-dev-remove").glob("*.csv.gz"))]
)
good = ["step", "gradient"]
print(
    "status",
    p.reason.value_counts().to_dict(),
    rem.reason.value_counts().to_dict(),
    t.status.value_counts().to_dict(),
)
print("rebuilt", rem.rebuilt_reason.value_counts().to_dict())
p[~p.reason.isin(good)].to_csv(out / "failures.csv", index=False)
p = p[p.reason.isin(good)]
keys = ["case", "scene", "seed", "huber"]
metrics = ["position", "heading", "map"]
paired = p.merge(
    p[p.method == "Full"][keys + metrics], on=keys, suffixes=("", "_full"), validate="many_to_one"
)
for name in metrics:
    paired["delta_" + name] = paired[name] - paired[name + "_full"]
paired.to_csv(out / "paired.csv", index=False)
primary = paired[
    paired.huber.isin([0, 2])
    & paired.method.isin(["D", "Full", "joint", "first_joint", "Uniform", "consistency"])
]
rows = []
for key, g in primary.groupby(["case", "method", "huber"]):
    r = dict(zip(["case", "method", "huber"], key, strict=True), n=len(g))
    for name in metrics:
        # Equal scene weighting within each complete seed block.
        z = (
            g.pivot(index="seed", columns="scene", values="delta_" + name)
            .reindex(columns=["straight", "R12", "hairpin"])
            .dropna()
            .mean(axis=1)
        )
        r[name] = g[name].mean()
        r["delta_" + name] = z.mean()
        r["wins_" + name] = (g["delta_" + name] < 0).sum()
        r["blocks"] = len(z)
        if len(z) >= 2:
            draws = np.random.default_rng(101).choice(z, (5000, len(z))).mean(axis=1)
            r["lo_" + name], r["hi_" + name] = np.quantile(draws, [0.025, 0.975])
    rows.append(r)
summary = pd.DataFrame(rows)
summary.to_csv(out / "summary.csv", index=False)
print(
    summary.pivot(index="case", columns=["huber", "method"], values="position").round(4).to_string()
)
print(
    summary.query("method=='joint'")[
        [
            "case",
            "huber",
            "n",
            "delta_position",
            "lo_position",
            "hi_position",
            "wins_position",
            "delta_map",
        ]
    ]
    .round(4)
    .to_string(index=False)
)
sens = p[(p.scene == "R12") & (p.seed == 101)].groupby(["method", "huber"])[metrics].mean()
sens.to_csv(out / "sensitivity.csv")
print(sens.round(4).to_string())
a["known"] = a.individual.notna()
a["flag"] = a.risk > 0.5
a["far"] = a.distance > 12
a["label"] = a.bad | (a["shift"] > 0)
a.groupby(["case", "label", "far"]).agg(
    n=("risk", "size"),
    known=("known", "mean"),
    flagged=("flag", "mean"),
    selected=("pick_joint", "mean"),
    D=("pick_D", "mean"),
).to_csv(out / "detection.csv")
print(a.groupby(["case", "label"])[["known", "flag", "pick_joint", "pick_D"]].mean().round(3))
print("normal quantiles", a[a.case == "clean"]["median"].quantile([0.9, 0.95, 0.99]))
print("prefix", t[t.status == "ok"].groupby(["case", "method"]).look.mean().unstack().round(2))
t.groupby(["case", "method", "status"]).look.agg(["size", "count", "mean"]).to_csv(out / "look.csv")
rem["harmful"] = rem.position > 0
rem["marked"] = rem.bad | (rem["shift"] > 0)
rem = rem[rem.reason.isin(good)]
stats = rem.groupby(["case", "level", "marked"]).agg(
    n=("reason", "size"),
    positive=("harmful", "mean"),
    position=("position", "mean"),
    map=("map", "mean"),
    max_gain=("position", "max"),
)
stats.to_csv(out / "removals.csv")
print(stats.round(6).to_string())
corr = []
for case, g in rem[rem.level == "obs"].groupby("case"):
    for feature in ["distance", "angle", "seen", "consistency", "D", "risk"]:
        for name in metrics:
            pair = g[[feature, name]].dropna()
            corr.append(
                dict(
                    case=case,
                    feature=feature,
                    error=name,
                    n=len(pair),
                    rho=pair.corr(method="spearman").iloc[0, 1],
                )
            )
pd.DataFrame(corr).to_csv(out / "spearman.csv", index=False)
fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
for ax, name, title in zip(axes[0], ["position", "map"], ["Position", "Landmark"], strict=True):
    for method, h in [("Full", 0), ("joint", 0), ("Full", 2), ("joint", 2), ("consistency", 2)]:
        values = summary[(summary.method == method) & (summary.huber == h)]
        ax.plot(values.case, 100 * values[name], "o-", label=method + (" + Huber" if h else ""))
    ax.set_ylabel(title + " RMSE (cm)")
    ax.grid(alpha=0.2)
axes[0, 0].legend(fontsize=8)
for method, g in t[t.status == "ok"].groupby("method"):
    axes[1, 0].plot(g.groupby("case").look.mean(), "o-", label=method)
axes[1, 0].set_ylabel("R12 usable lookahead (m), seed 101")
axes[1, 0].legend(fontsize=8)
for case, g in rem[rem.level == "obs"].groupby("case"):
    axes[1, 1].plot(np.sort(g.position) * 1000, np.arange(1, len(g) + 1) / len(g), label=case)
axes[1, 1].set(
    xscale="symlog", xlabel="Position RMSE reduction after deletion (mm)", ylabel="Empirical CDF"
)
axes[1, 1].legend(fontsize=8)
fig.suptitle("Development only | 50% selection | successful paired solves")
fig.savefig(out / "development.png", dpi=140)
