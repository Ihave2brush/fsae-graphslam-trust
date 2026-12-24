"""E3 diagnostics use true geometry only after selections have been recorded."""

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from analyze_sweep import cfg
from matplotlib import pyplot as plt

from fsae_graphslam.simulation import center


def classify(d):
    curvature = d["meta"]["curvature"]
    s = np.arange(0, 50.01, 6 if d["scene"] == "T1-S0-6m" else 3.5)
    p = center(s, curvature, 15)
    normal = np.c_[-np.sin(p[:, 2]), np.cos(p[:, 2])]
    cones = (
        p[:, None, :2] + normal[:, None, :] * np.array([1, -1])[None, :, None] * 1.864
    ).reshape(-1, 2)
    dist = np.linalg.norm(np.array(d["landmarks"])[:, None] - cones, axis=2)
    assert np.max(dist.min(axis=1)) < 1e-8
    ids = dist.argmin(axis=1)
    sides = (1 - 2 * (ids % 2)) * np.sign(curvature)
    sides[s[ids // 2] <= 15] = 0
    return sides


def geometry(d):
    poses = np.array(d["truth"])[d["pose"]]
    vec = np.array(d["landmarks"])[d["cone"]] - poses[:, :2]
    return np.linalg.norm(vec, axis=1), np.angle(
        (vec[:, 0] + 1j * vec[:, 1]) * np.exp(-1j * poses[:, 2])
    )


def diagnostics(d):
    dist, angle = geometry(d)
    sides = classify(d)[d["cone"]]
    cone = np.array(d["cone"])
    relax = next(r for r in d["results"] if r["method"] == "SQP")["relaxation"]
    gradient = np.array(relax["gradient"])
    price = relax["price"]
    for row in d["results"]:
        if row["b"] == 0:
            continue
        ids = np.array(row["ids"])
        selected = dist[ids]
        output = dict(
            scene=d["scene"],
            mode=d["mode"],
            seed=d["seed"],
            curvature=d["meta"]["curvature"],
            method=row["method"],
            b=row["b"],
            mean_range=selected.mean(),
            far_share=np.mean(selected > 12),
            far_bias=np.mean(selected > 12) - np.mean(dist > 12),
            span_deg=np.rad2deg(
                np.mean([np.ptp(angle[ids][cone[ids] == j]) for j in range(d["L"])])
            ),
            price=price,
            kkt_gap=relax["gap"],
            gradient_at_160=gradient[ids].mean(),
            range_p10=np.quantile(selected, 0.1),
            range_p90=np.quantile(selected, 0.9),
        )
        for sign, label in [(1, "inner"), (-1, "outer")]:
            if np.any(sides == sign):
                output[label] = sum(sides[ids] == sign) / sum(sides == sign)
        yield output


def compare(folder):
    rows = []
    paired = []
    for file in sorted((folder / "raw").glob("*-constant-*.gz")):
        with gzip.open(file, "rt") as f:
            a = json.load(f)
        with gzip.open(str(file).replace("-constant-", "-BEV-"), "rt") as f:
            b = json.load(f)
        for key in ("truth", "landmarks", "pose", "cone", "seed"):
            assert a[key] == b[key]
        for d in [a, b]:
            rows.extend(diagnostics(d))
        for x, y in zip(a["results"], b["results"], strict=True):
            assert (x["method"], x["b"]) == (y["method"], y["b"])
            if x["b"] == 0:
                continue
            paired.append(len(set(x["ids"]) & set(y["ids"])) / x["b"])
    assert len(rows) == 2 * len(paired) and len(paired) == 550
    df = pd.DataFrame(rows)
    df.to_csv(folder / "geometry.csv", index=False)
    keys = ["scene", "method", "b"]
    const = df[df["mode"] == "constant"].reset_index(drop=True)
    bev = df[df["mode"] == "BEV"].reset_index(drop=True)
    assert const[keys + ["seed"]].equals(bev[keys + ["seed"]])
    diff = const[keys + ["seed"]].copy()
    diff["overlap"] = paired
    for col in ["mean_range", "far_share", "span_deg", "inner", "outer"]:
        diff[col] = bev[col] - const[col]
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    samples = rng.integers(5, size=(cfg["bootstrap_samples"], 5))
    groups = []
    for key, g in diff.groupby(keys):
        assert len(g) == 5
        result = dict(zip(keys, key, strict=True))
        for col in ["overlap", "mean_range", "far_share", "span_deg", "inner", "outer"]:
            v = g[col].to_numpy()
            result[col] = v.mean()
            result[col + "_lo"], result[col + "_hi"] = np.quantile(
                v[samples].mean(axis=1), [0.025, 0.975]
            )
        groups.append(result)
    pd.DataFrame(groups).to_csv(folder / "mode_delta.csv", index=False)
    return df


def plot(folder, df):
    summary = pd.read_csv(folder / "summary.csv")
    picks = summary[summary.method.isin(["Greedy", "Random", "Uniform"])]
    minimal = []
    for key, g in picks.groupby(["scene", "mode", "method"]):
        result = dict(zip(["scene", "mode", "method"], key, strict=True))
        for i in range(3):
            result[f"min_b_{i}"] = g[g[f"quality{i}"]].b.min()
        minimal.append(result)
    pd.DataFrame(minimal).to_csv(folder / "qualifying.csv", index=False)
    scores = df[(df.method == "Greedy") & (df.b == 160)]
    print(
        scores.groupby("mode")[["mean_range", "far_share", "far_bias", "span_deg", "price"]].mean()
    )
    print("KKT max", scores.kkt_gap.max())
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for mode, color in [("constant", "#125d82"), ("BEV", "#c2512e")]:
        group = (
            scores[scores["mode"] == mode]
            .groupby("scene")
            .mean(numeric_only=True)
            .sort_values("curvature")
        )
        main = group.drop("T1-S0-6m")
        for ax, col, title in zip(
            axes[0],
            ["mean_range", "far_bias", "price"],
            ["Selected distance (m)", "Far share minus candidate share", "Tangent marginal value"],
            strict=True,
        ):
            ax.plot(main.curvature, main[col], "o-", label=mode, color=color)
            ax.scatter(0, group.loc["T1-S0-6m", col], marker="x", s=75, color=color)
            ax.set(title=title, xlabel="Signed curvature (1/m)")
        for ax, b in zip(axes[1], cfg["e3_budgets"], strict=True):
            series = (
                picks[(picks["mode"] == mode) & (picks.method == "Greedy") & (picks.b == b)]
                .set_index("scene")
                .loc[main.index]
            )
            ax.plot(main.curvature, series.delta_pos * 100, "o-", color=color)
            ax.fill_between(
                main.curvature.to_numpy(),
                series.pos_lo.to_numpy() * 100,
                series.pos_hi.to_numpy() * 100,
                color=color,
                alpha=0.15,
            )
            ax.set(title=f"B={b} · position RMSE minus Full (cm)", xlabel="Signed curvature (1/m)")
    axes[0, 0].legend()
    for ax in axes.flat:
        ax.grid(alpha=0.25)
    fig.suptitle(
        "E3 | Greedy · top: B=160 (× sparse straight) · bottom: 95% paired intervals · 20261216-e3"
    )
    fig.savefig(folder / "curvature.png", dpi=135)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
    for i, mode in enumerate(["constant", "BEV"]):
        with gzip.open(folder / f"raw/T1-L-R12-{mode}-11.json.gz", "rt") as f:
            d = json.load(f)
        ids = next(
            row["ids"] for row in d["results"] if row["method"] == "Greedy" and row["b"] == 160
        )
        p = np.array(d["truth"])
        m = np.array(d["landmarks"])
        segments = np.stack([p[np.array(d["pose"])[ids], :2], m[np.array(d["cone"])[ids]]], axis=1)
        ax = axes[i, 0]
        ax.plot(segments[:, :, 0].T, segments[:, :, 1].T, color="#0d8492", alpha=0.18, lw=0.65)
        ax.scatter(*m.T, s=18, color="#ca592c")
        ax.plot(*p[:, :2].T, color="#182d48")
        ax.set(
            title=mode + " · selected observations", aspect="equal", xlabel="x (m)", ylabel="y (m)"
        )
        dist, _ = geometry(d)
        axes[i, 1].hist(
            [dist, dist[ids]],
            bins=np.arange(0, 22, 2),
            density=True,
            label=["Candidates", "Greedy"],
            color=["#bed4d4", "#166176"],
        )
        axes[i, 1].set(xlabel="Distance (m)", ylabel="Density (1/m)")
        axes[i, 1].legend()
    fig.suptitle("E3  |  R12 left · seed 11 · B=160 · 20261216-e3")
    fig.savefig(folder / "observations.png", dpi=135)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    plot(folder, compare(folder))
