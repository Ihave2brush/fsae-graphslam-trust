"""Summarize paired raw records, never pooling timing repeats as separate seeds."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt

cfg = yaml.safe_load(Path("configs/sweep.yaml").read_text())
metrics = ["pos", "yaw", "map", "total"]
keys = ["scene", "mode", "b", "method"]


def load(folder):
    rows = []
    for file in sorted((folder / "raw").glob("*.json.gz")):
        with gzip.open(file, "rt") as stream:
            d = json.load(stream)
        ref = d["results"][1]
        assert ref["method"] == "Full" and ref["ok"]
        for r in d["results"]:
            t = np.median(r["times"], axis=0)
            row = {
                k: r.get(k) for k in ["method", "b", "ok", "D", "A", "E", "condition", "upper_gap"]
            }
            row.update({k: d[k] for k in ["scene", "mode", "seed", "K", "L"]})
            row.update(dict(zip(metrics[:3], r["rmse"], strict=True)))
            row.update(dict(zip(["init", "build", "choose", "solve", "total"], t, strict=True)))
            row["seen"] = d["L"] / d["meta"]["generated"]
            row["fraction"] = r["b"] / d["K"]
            row["select"] = row["build"] + row["choose"]
            row["price"] = r["relaxation"].get("price")
            row["certificate"] = r["relaxation"].get("gap")
            row["bound"] = r["relaxation"].get("upper")
            if r["b"]:
                assert min(r["counts"]) >= 1 and sum(r["counts"]) == r["b"] == len(set(r["ids"]))
                idx = np.array(r["ids"])
                ranges = np.array(d["ranges"])[idx]
                row["range"] = ranges.mean()
                row["far"] = np.mean(ranges > 12)
                cone = np.array(d["cone"])[idx]
                angles = np.array(d["angles"])[idx]
                row["span"] = np.mean([np.ptp(angles[cone == i]) for i in range(d["L"])])
                row["per_cone"] = r["b"] / d["L"]
            rows.append(row)
    df = pd.DataFrame(rows)
    ref = df[df.method == "Full"].set_index(["scene", "mode", "seed"])
    df = df.join(
        ref[metrics].add_suffix("_full"), on=["scene", "mode", "seed"], validate="many_to_one"
    )
    for col in metrics:
        df["delta_" + col] = df[col] - df[col + "_full"]
    df.to_csv(folder / "paired.csv", index=False)
    return df


def summarize(df, folder):
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples = rng.integers(len(cfg["seeds"]), size=(cfg["bootstrap_samples"], len(cfg["seeds"])))
    rows = []
    for key, group in df.groupby(keys):
        assert sorted(group.seed) == cfg["seeds"]
        row = dict(zip(keys, key, strict=True))
        row.update(group.select_dtypes("number").drop(columns=["seed"]).mean().to_dict())
        row.update(n=len(group), failures=int((~group.ok).sum()))
        for col in metrics:
            a = group.sort_values("seed")["delta_" + col].to_numpy()
            lo, hi = np.quantile(a[samples].mean(axis=1), [0.025, 0.975])
            row[col + "_lo"] = lo
            row[col + "_hi"] = hi
        for i, threshold in enumerate(cfg["allowances"]):
            row[f"quality{i}"] = not row["failures"] and all(
                row[c + "_hi"] <= limit for c, limit in zip(metrics[:3], threshold, strict=True)
            )
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary["speedup"] = summary.total_full / summary.total
    summary["net"] = summary.quality1 & (summary.total_hi < 0)
    summary.to_csv(folder / "summary.csv", index=False)
    print(len(df), "estimates;", len(summary), "groups; failures", int((~df.ok).sum()))
    print("net wins", summary[summary.net].groupby("method").size().to_dict())
    if df.certificate.notna().any():
        print("max tangent gap", df.certificate.max())
    return summary


def front(a):
    return np.array([not np.any(np.all(a <= v, axis=1) & np.any(a < v, axis=1)) for v in a])


def e2(summary, folder):
    fig, axes = plt.subplots(2, 4, figsize=(16, 8), layout="constrained")
    fronts = []
    for axs, (scene, g) in zip(axes, summary.groupby("scene"), strict=True):
        data = g[g.method != "Odom"].copy()
        data["theory"] = front(np.c_[data.b, -data.D])
        data["engineering"] = front(data[metrics].values)
        data["knee"] = False
        for method, series in data.groupby("method"):
            series = series.sort_values("b")
            if method == "SQP":
                axs[0].plot(series.b, series["bound"], "k--", label="Tangent bound")
            for ax, c in zip(axs, ["D", "pos", "total", "map"], strict=True):
                x = series.total if c == "map" else series.b
                ax.plot(x, series[c], ".-", label=method, ms=7)
            if len(series) > 2:
                x = series.b.to_numpy()
                y = series.pos.to_numpy()
                distance = (y[0] - y) / max(1e-15, y[0] - y[-1]) - (x - x[0]) / np.ptp(x)
                i = distance.argmax()
                if distance[i] > 0 and i not in (0, len(x) - 1):
                    data.loc[series.index[i], "knee"] = True
                    axs[1].scatter(x[i], y[i], s=80, facecolors="none", edgecolors="k")
        fronts.append(data)
        for ax, title in zip(
            axs, ["D score", "Position RMSE (m)", "Total (ms)", "Map RMSE (m)"], strict=True
        ):
            ax.set(
                title=scene + " · " + title, xlabel="Total (ms)" if ax == axs[3] else "Observations"
            )
            ax.grid(alpha=0.2)
        axs[2].set_yscale("log")
        axs[3].set_xscale("log")
        for ax, col, flag in [(axs[0], "b", "theory"), (axs[3], "total", "engineering")]:
            f = data[data[flag]]
            ax.scatter(
                f[col],
                f["D" if flag == "theory" else "map"],
                marker="s",
                facecolors="none",
                edgecolors="black",
                s=65,
            )
    pd.concat(fronts).to_csv(folder / "fronts.csv", index=False)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(
        "E2   |   5 seeds · rings: position knees · squares: non-dominated designs · 20261216-e2"
    )
    fig.savefig(folder / "pareto.png", dpi=135)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for axs, (scene, g) in zip(axes, summary.groupby("scene"), strict=True):
        for method, series in g[~g.method.isin(["Odom", "Full"])].groupby("method"):
            for ax, col in zip(axs, ["yaw", "select", "solve"], strict=True):
                ax.plot(series.b, series[col], ".-", label=method)
                ax.set(
                    xlabel="Observations",
                    title=scene
                    + " · "
                    + dict(
                        yaw="Heading RMSE (rad)",
                        select="Selection incl. build (ms)",
                        solve="GN (ms)",
                    )[col],
                )
        axs[1].set_yscale("log")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("E2   |   Cost breakdown · 20261216-e2")
    fig.savefig(folder / "breakdown.png", dpi=130)


if __name__ == "__main__":
    stage = sys.argv[1]
    folder = Path(sys.argv[2])
    df = load(folder)
    summary = summarize(df, folder)
    if stage == "e2":
        e2(summary, folder)
