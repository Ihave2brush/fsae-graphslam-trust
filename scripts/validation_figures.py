"""Build figures from saved simulation outputs only."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def curves(path):
    data = pd.read_csv(path / "common.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    colors = {
        "joint": "#b94720",
        "D": "#7865a5",
        "Random": "#73818a",
        "Uniform": "#007971",
        "spread": "#bb8100",
        "Full": "#142b42",
    }
    for ax, (col, label, scale) in zip(
        axes.flat,
        [
            ("position", "Position RMSE (cm)", 100),
            ("map", "Map RMSE (cm)", 100),
            ("heading", "Heading RMSE (mrad)", 1000),
            ("look", "Usable lookahead (m)", 1),
        ],
        strict=True,
    ):
        for method, color in colors.items():
            y = data[data.method == method].groupby("rate")[col].mean() * scale
            if method == "Full":
                ax.axhline(y.iloc[0], ls="--", color=color, label=method)
            else:
                ax.plot(y.index, y, "o-", ms=4, color=color, label=method)
        ax.set(xlabel="Observations retained (%)", ylabel=label)
        ax.grid(alpha=0.2)
    axes[0, 0].legend(ncol=2, fontsize=8)
    fig.suptitle(f"E4.1   |   Huber 2   ·   {len(data) // 36} matched graphs   ·   common frames")
    fig.savefig(path / "curves.png", dpi=160)
    plt.close(fig)


def track(path):
    d = pd.read_csv(path / "raw.csv")
    assert d.reason.isin(["step", "gradient", "odom"]).all()
    assert len(d) == 36 and not d.duplicated(["seed", "part", "method"]).any()
    for (seed, part), group in d.groupby(["seed", "part"]):
        with np.load(path / f"{seed}-{part}.npz") as data:
            for row in group.itertuples():
                err = data[row.method][1:] - data["poses"][1:]
                np.testing.assert_allclose(np.sqrt(np.mean((err[:, :2] ** 2).sum(1))), row.position)
                yaw = (err[:, 2] + np.pi) % (2 * np.pi) - np.pi
                np.testing.assert_allclose(np.sqrt(np.mean(yaw**2)), row.heading)
                if row.method != "Odometry":
                    ids = data[row.method + "_ids"]
                    assert len(np.unique(ids)) == row.b and 0 <= min(ids) <= max(ids) < row.K
                    delta = data[row.method + "_map"] - data["cones"]
                    np.testing.assert_allclose(np.sqrt(np.mean((delta**2).sum(1))), row.map)
    ref = d[d.method == "Full"].set_index(["part", "seed"]).total_s
    d["speedup"] = ref.reindex(pd.MultiIndex.from_frame(d[["part", "seed"]])).to_numpy() / d.total_s
    d["retained"] = d.b / d.K
    metrics = [
        "position",
        "heading",
        "map",
        "end_error",
        "retained",
        "select_s",
        "solve_s",
        "total_s",
        "speedup",
    ]
    table = d.groupby(["part", "method"])[metrics].mean()
    table.to_csv(path / "summary.csv")
    print(table.round(4).to_string())
    fig, axes = plt.subplots(3, 2, figsize=(13, 10), layout="constrained")
    for row, seed in enumerate(sorted(d.seed.unique())):
        arr = np.load(path / f"{seed}-lap.npz")
        for ax, method in zip(axes[row], ["Full", "joint"], strict=True):
            ax.scatter(*arr["cones"].T, s=9, color="#bbc5ca", label="True cones")
            ax.scatter(
                *arr[method + "_map"].T, s=8, color="#db662c", marker="x", label="Est. cones"
            )
            ax.plot(*arr["poses"][:, :2].T, color="#24394a", label="True path", lw=2)
            ax.plot(*arr[method][:, :2].T, color="#00a190", ls="--", label="Est. path")
            ax.set(title=f"{seed}   /   {method}", xlabel="x (m)", ylabel="y (m)")
            ax.set_aspect("equal")
    axes[0, 0].legend(ncol=2, fontsize=7)
    fig.suptitle("E5   |   240 m synthetic lap   ·   Huber 2")
    fig.savefig(path / "lap.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    {"curves": curves, "track": track}[sys.argv[1]](Path(sys.argv[2]))
