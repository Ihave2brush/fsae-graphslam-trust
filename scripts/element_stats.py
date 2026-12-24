"""Per-phase paired diagnostics and mirror plots for E4."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_sweep import cfg
from matplotlib import pyplot as plt


def diagnostics(d):
    m = d["meta"]
    phase = np.array(m["phase"])
    s = np.array(m["s"])
    zone = np.array(m["zone"])[m["seen_ids"]]
    pose, cone = np.array(d["pose"]), np.array(d["cone"])
    rows = []
    for label in np.unique(phase):
        at = (phase == label) & (s > 0)
        visible = np.flatnonzero(at[pose])
        landmarks = np.unique(cone[visible])
        for r in d["results"]:
            pos = np.array(r["position"])[at]
            yaw = np.array(r["heading"])[at]
            ids = np.intersect1d(visible, r["ids"]).astype(int)
            row = dict(
                scene=d["scene"],
                seed=d["seed"],
                phase=label,
                method=r["method"],
                b=r["b"],
                frames=int(at.sum()),
                candidates=len(visible),
                retained=len(ids),
                speed=np.mean(np.array(m["speed"])[at]),
                pos=np.sqrt(np.mean(pos**2)),
                yaw=np.sqrt(np.mean(yaw**2)),
                peak=max(pos),
                fail=int(not r["ok"]),
            )
            if r["b"] and len(landmarks):
                row["map"] = np.sqrt(np.mean(np.array(r["map_error"])[landmarks] ** 2))
            for sign, name in [(1, "inner"), (-1, "outer")]:
                count = sum(zone[cone[visible]] == sign)
                row[name + "_n"] = count
                if count:
                    row[name + "_rate"] = sum(zone[cone[ids]] == sign) / count
            rows.append(row)
    return rows


def draw(data, folder):
    fig, axes = plt.subplots(6, 2, figsize=(12, 17), layout="constrained")
    for ax, d in zip(axes.flat, data, strict=True):
        m = d["meta"]
        for line in np.array(m["boundary"]):
            ax.plot(*line.T, lw=0.7, color="#85939a")
        for side, color in [(1, "#137bc0"), (-1, "#efae13")]:
            ax.scatter(*np.array(m["cones"])[np.array(m["side"]) == side].T, s=10, c=color)
        ax.plot(*np.array(d["truth"])[:, :2].T, color="black", label="Truth", lw=1.5)
        for r in d["results"]:
            if r["method"] in ("Full", "Odom", "Greedy") and (
                r["method"] != "Greedy" or r["b"] == 160
            ):
                ax.plot(*np.array(r["path"])[:, :2].T, label=r["method"], ls="--", lw=0.9)
        ax.set(aspect="equal", title=m["name"], xlabel="x (m)", ylabel="y (m)")
    axes[0, 0].legend(ncol=2, fontsize=7)
    fig.suptitle("E4   |   Mirrored elements · seed 11 · Greedy B=160 · 20261216-e4")
    fig.savefig(folder / "elements.png", dpi=125)
    plt.close(fig)
    fig, axes = plt.subplots(6, 3, figsize=(15, 15), layout="constrained")
    for axs, d in zip(axes, data[::2], strict=True):
        m = d["meta"]
        s = m["s"]
        for r in d["results"]:
            if r["method"] == "Full" or r["b"] == 160:
                axs[0].plot(s, np.array(r["position"]) * 100, label=r["method"], lw=1)
                axs[1].plot(s, np.rad2deg(r["heading"]), lw=1)
        axs[0].set_ylabel(d["scene"])
        axs[2].plot(s, m["speed"], color="#297c7a", label="m/s")
        axs[2].plot(s, np.array(m["curvature"]) * 10, color="#cb6f21", label="10 × curvature")
        axs[2].plot(
            s, np.bincount(d["pose"], minlength=len(s)), lw=0.8, color="#655588", label="obs/frame"
        )
        for ax in axs:
            ax.grid(alpha=0.2)
            for i in np.flatnonzero(np.array(m["phase"])[1:] != np.array(m["phase"])[:-1]):
                ax.axvline(s[i + 1], color="gray", ls=":", lw=1)
    axes[0, 0].legend(fontsize=7)
    axes[0, 2].legend(fontsize=7)
    for ax, title in zip(
        axes[0],
        ["Position error (cm)", "Heading error (deg)", "Speed, 10κ (1/m) and observations"],
        strict=True,
    ):
        ax.set_title(title)
    fig.supxlabel("Distance (m)")
    fig.suptitle(
        "E4   |   First turn left · seed 11 · B=160 · dotted lines: phase boundaries · 20261216-e4"
    )
    fig.savefig(folder / "profiles.png", dpi=120)
    plt.close(fig)


def main(folder):
    rows = []
    plots = []
    geometry = []
    for file in sorted((folder / "raw").glob("*.gz")):
        with gzip.open(file, "rt") as f:
            d = json.load(f)
        rows.extend(diagnostics(d))
        if d["seed"] == 11:
            plots.append(d)
            m = d["meta"]
            geometry.append(
                dict(
                    scene=d["scene"],
                    length=m["length"],
                    N=len(m["s"]),
                    K=d["K"],
                    L=d["L"],
                    clearance=m["clearance"],
                    max_shift_mm=max(m["offset"]) * 1000,
                    min_arc=np.min(m["spacing"]),
                    max_arc=np.max(m["spacing"]),
                    min_chord=np.min(m["chord"]),
                    max_chord=np.max(m["chord"]),
                    peak_ay=np.max(np.square(m["speed"]) * abs(np.array(m["curvature"]))),
                )
            )
    assert len(plots) == 12
    pd.DataFrame(geometry).to_csv(folder / "geometry.csv", index=False)
    frame = pd.DataFrame(rows)
    frame.to_csv(folder / "phases.csv", index=False)
    keys = ["scene", "phase", "seed"]
    ref = frame[frame.method == "Full"].set_index(keys)
    frame = frame.join(ref[["pos", "yaw", "map"]].add_suffix("_ref"), on=keys)
    samples = np.random.default_rng(cfg["bootstrap_seed"]).integers(5, size=(5000, 5))
    records = []
    groups = ["scene", "phase", "method", "b"]
    for key, g in frame.groupby(groups):
        assert len(g) == 5
        result = dict(zip(groups, key, strict=True))
        result.update(g.drop(columns=["seed"]).mean(numeric_only=True).to_dict())
        for col in ["pos", "yaw", "map"]:
            delta = (g[col] - g[col + "_ref"]).to_numpy()
            result[col + "_lo"], result[col + "_hi"] = np.quantile(
                delta[samples].mean(axis=1), [0.025, 0.975]
            )
        records.append(result)
    pd.DataFrame(records).to_csv(folder / "phase_summary.csv", index=False)
    draw(plots, folder)
    a = pd.read_csv(folder / "summary.csv")
    subset = a[a.method.isin(["Greedy", "Uniform", "Random"])].copy()
    subset["tier"] = np.where(subset.scene.str.contains("X"), "stress", "primary")
    print(
        subset.groupby(["tier", "method", "b"])[
            ["delta_pos", "delta_yaw", "delta_map", "delta_total"]
        ].mean()
    )
    print(subset.nlargest(4, "delta_pos")[["scene", "method", "b", "delta_pos"]])
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), layout="constrained")
    for ax, col, title in zip(
        axes,
        ["delta_pos", "delta_total"],
        ["Position RMSE difference (cm)", "Total time difference (ms)"],
        strict=True,
    ):
        table = subset.pivot(index="scene", columns=["method", "b"], values=col)
        values = table.values * (100 if col == "delta_pos" else 1)
        limit = np.max(abs(values))
        ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
        ax.set_xticks(range(6), [f"{m}\n{b:.0f}" for m, b in table.columns])
        ax.set_yticks(range(12), table.index)
        ax.set_title(title)
        for i, j in np.ndindex(values.shape):
            ax.text(
                j,
                i,
                f"{values[i, j]:+.1f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if abs(values[i, j]) > 0.55 * limit else "black",
            )
    fig.suptitle("E4   |   Paired differences vs Full · five seeds · 20261216-e4")
    fig.savefig(folder / "stress.png", dpi=140)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
