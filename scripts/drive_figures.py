"""Generate comparison figures from the archived solver states, with no new optimization."""

import gzip
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from drive_run import BASE, CFG, JOBS, LOC, MAP, NAME, ROOT, course, lap, prefix, run, unpack
from matplotlib.collections import LineCollection
from matplotlib.colors import PowerNorm

OUT = ROOT / "figures"
NAMES = [j[0] for j in JOBS]
COLORS = ["#646D80", "#1175B6", "#D14A24"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "figure.dpi": 120,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#a1a9b5",
        "axes.labelcolor": "#334155",
        "axes.titlecolor": "#142941",
    }
)


def save(fig, key):
    fig.savefig(OUT / (key + ".pdf"), bbox_inches="tight")
    fig.savefig(OUT / (key + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)


def axes(n=1, h=4, w=10):
    return plt.subplots(1, n, figsize=(w, h), layout="constrained")


def mapfig(d):
    _, xy, _, world, _, _ = course()
    fig, a = axes(h=5)
    a.plot(*xy.T, lw=0.9, color="#969fae", zorder=0)
    for i, color, label in ((0, "#0878bd", "Left"), (1, "#dfac06", "Right")):
        a.scatter(*world[2 + i :: 2].T, c=color, s=11, label=label)
    a.scatter(*world[:2].T, color="#e9672e", marker="s", s=30, label="Start / finish")
    a.annotate("Direction", xy=(19, 0), xytext=(0, 5), arrowprops={"arrowstyle": "->"})
    a.set(
        aspect="equal",
        xlabel="East (m)",
        ylabel="North (m)",
        title="T4   |   490 m closed course    ·    280 cones",
    )
    a.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False)
    save(fig, "TD01-course")
    # First common seed in a pre-defined priority order, without selecting by error.
    key = next(
        (scene, seed)
        for scene in ["burst", "clean", "mixed"]
        for seed in CFG["trackdrive"]
        if d[(d.scene == scene) & (d.seed == seed)].map_cm.count() == 3
    )
    scene, seed = key
    s = lap(scene, seed)
    u = prefix(s.view, len(s.view.data.time_s))
    fig, ax = plt.subplots(3, 1, figsize=(10, 11), layout="constrained")
    for a, name, col in zip(ax, NAMES, COLORS, strict=True):
        path = MAP / run.key((NAME, scene, seed)) / (name + ".json.gz")
        f = json.load(gzip.open(path))["value"]["full"]
        p, m = unpack(u.data, np.array(f["state"]))
        a.scatter(*world.T, c="#c5cbd4", s=12, label="True cone")
        a.scatter(*m.T, c=col, s=7, marker="x", lw=0.8, label="Estimated cone")
        a.plot(*p[:, :2].T, c=col, lw=0.65, label="Estimated path")
        a.plot(*xy.T, color="black", lw=0.45, ls="--", label="True path")
        a.set(
            aspect="equal",
            ylabel="North (m)",
            title=f"{name}   |   {scene} {seed}    ·    Map RMSE {100 * f['map']:.2f} cm",
        )
    ax[-1].set_xlabel("East (m)")
    ax[-1].legend(ncol=4, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "TD02-map")
    common = (
        d.dropna(subset=["before_cm", "map_cm"])
        .groupby(["seed", "scene"])
        .filter(lambda x: len(x) == 3)
    )
    fig, a = axes(w=6)
    for i, (name, col) in enumerate(zip(NAMES, COLORS, strict=True)):
        means = common[common.model == name][["before_cm", "map_cm"]].mean()
        a.bar(np.arange(2) + (i - 1) * 0.24, means, width=0.22, label=name, color=col)
    a.set(
        xticks=[0, 1],
        xticklabels=["Before gate revisit", "Lap end"],
        ylabel="Mean map RMSE (cm)",
        title=f"Lap 1   |   Common graphs n = {len(common) // 3}",
    )
    a.legend(frameon=False)
    save(fig, "TD03-closure")


def localization(laps):
    valid = laps[laps.status == "complete"].copy()
    keys = ["scene", "seed", "lap"]
    common = valid.groupby(keys).filter(lambda g: len(g) == 3)
    if not len(common):
        raise ValueError("no paired laps")
    common.to_csv(BASE / "paired_laps.csv", index=False)
    agg = common.groupby(["scene", "model"]).agg(
        laps=("seed", "size"),
        pos_cm=("pos_cm", "mean"),
        heading_deg=("heading_deg", "mean"),
        ms=("ms", "median"),
        failed=("failed", "sum"),
        updates=("updates", "sum"),
        unmatched=("unmatched_updates", "sum"),
        changed=("changed", "sum"),
    )
    agg.to_csv(BASE / "localization_summary.csv")
    for metric, label, key in [
        ("pos_cm", "Mean position RMSE (cm)", "TD04-position"),
        ("ms", "Median lap mean (ms/update)", "TD06-runtime"),
    ]:
        fig, ax = axes(3, w=12, h=3.7)
        for a, scene in zip(ax, CFG["continuous"], strict=True):
            sub = common[common.scene == scene]
            for name, col in zip(NAMES, COLORS, strict=True):
                x = sub[sub.model == name].groupby("lap")[metric]
                y = x.mean() if metric == "pos_cm" else x.median()
                a.plot(y.index, y.values, "o-", ms=4, label=name, color=col)
            a.set(
                title=f"{scene.title()}   ·   paired seeds = {sub.seed.nunique()}",
                xlabel="Lap",
                xticks=range(2, 11),
            )
            if metric == "pos_cm" and scene == "burst":
                a.set_yscale("log")
                a.minorticks_off()
                a.set_yticks(
                    [20, 25, 50, 100, 200, 300], labels=["20", "25", "50", "100", "200", "300"]
                )
                a.set_ylim(17, 370)
            a.grid(axis="y", alpha=0.25)
        ax[0].set_ylabel(label)
        ax[-1].legend(fontsize=8, frameon=False)
        save(fig, key)
    selected = next(
        (scene, int(g.seed.min()))
        for scene in ("burst", "clean", "mixed")
        if len(g := common[common.scene == scene])
    )
    scene, seed = selected
    fig, axes3 = plt.subplots(3, 1, figsize=(10, 11), layout="constrained")
    records = []
    for name in NAMES:
        f = LOC / f"{scene}_{seed}_{name}" / "10-solve.json.gz"
        records.append(json.load(gzip.open(f)))
    p = lap(scene, seed, 10).truth[0][[r[0] for r in records[0]["rows"]], :2]
    limit = np.percentile([r["position_cm"] for r in records], 98)
    for a, name, r in zip(axes3, NAMES, records, strict=True):
        artist = LineCollection(
            np.stack((p[:-1], p[1:]), axis=1),
            array=np.array(r["position_cm"][1:]),
            cmap="inferno",
            norm=PowerNorm(0.4, vmin=0, vmax=limit),
            linewidth=3,
        )
        a.add_collection(artist)
        a.autoscale()
        a.set(
            aspect="equal",
            ylabel="North (m)",
            title=f"{name}   |   Lap 10   ·   {scene} {seed}   ·   RMSE {r['pos_cm']:.2f} cm",
        )
    axes3[-1].set_xlabel("East (m)")
    fig.colorbar(
        artist,
        ax=axes3,
        label="Position error (cm)  ·  clipped at pooled P98",
        extend="max",
        shrink=0.7,
    )
    save(fig, "TD05-spatial")


def additional():
    df = pd.read_csv(ROOT / "sweep/contrast_model.csv").set_index("model")
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for a, k, label, default in zip(
        ax.flat,
        ["phi0", "r0", "gamma", "epsilon"],
        ["GM scale", "Midpoint (m)", "Slope (1/m)", "Floor ratio"],
        [16, 10, 0.7, 0.25],
        strict=True,
    ):
        rows = [
            (float(i.split("-")[-1]), r.map_cm, r.pos_cm, r.n)
            for i, r in df.iterrows()
            if i.startswith("M5-" + k + "-")
        ]
        rows.append((default, 0, 0, 71))
        x, m, p, n = np.array(sorted(rows)).T
        a.axhline(0, color="#98a4b4", lw=1)
        a.plot(x, m, "o-", label="Map", color=COLORS[1])
        a.plot(x, p, "s--", label="Position", color=COLORS[2])
        a.set(title=label, xticks=x, ylabel="Paired change (cm)")
        a.set_xticks(x, [f"{v:g}\nn={int(c)}" for v, c in zip(x, n, strict=True)])
    ax[0, 0].legend(frameon=False)
    save(fig, "GN-sensitivity")
    fig, ax = axes(2, w=10)
    for a, folder, title in zip(
        ax, ["holdout", "drive/mapping"], ["New seeds", "T4 mapping"], strict=True
    ):
        d = pd.read_csv(ROOT / folder / "summary.csv")
        for _, r in d.iterrows():
            a.scatter(r.ms, r.map_cm, s=45)
            a.annotate(r.model, (r.ms, r.map_cm), xytext=(4, 5), textcoords="offset points")
        a.set(
            title=f"{title}   ·   n = {int(d.common.iloc[0])}",
            xlabel="Median single-core time (ms)",
            ylabel="Mean map RMSE (cm)",
            yscale="log",
        )
        a.margins(x=0.22, y=0.24)
        a.grid(alpha=0.2)
    save(fig, "accuracy-efficiency")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mapfig(pd.read_csv(MAP / "endpoints.csv"))
    localization(pd.read_csv(LOC / "laps.csv"))
    additional()
