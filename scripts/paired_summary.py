"""Within-scene seed-paired intervals. Report missing pairs explicitly."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path):
    df = pd.read_csv(path / "raw.csv")
    ok = df[df.reason.isin(["step", "gradient"])].copy()
    timeline = "look" in df
    metrics = ["look"] if timeline else ["position", "heading", "map"]
    if timeline:
        ok["huber"] = 2
        ok = ok[~ok.floor.astype(bool)]
    keys = ["scene", "case", "seed", "huber"] + (["frame"] if timeline else [])
    paired = ok.merge(
        ok[ok.method == "Full"][keys + metrics],
        on=keys,
        suffixes=("", "_full"),
        validate="many_to_one",
    )
    group = ["scene", "case", "method", "rate", "huber"]
    rows = []
    rng = np.random.default_rng(20261216)
    for labels, table in paired.groupby(group):
        for metric in metrics:
            vals = table.dropna(subset=[metric, metric + "_full"])
            by_seed = vals.groupby("seed")[[metric, metric + "_full"]].mean()
            if not len(by_seed):
                continue
            diff = by_seed[metric] - by_seed[metric + "_full"]
            ci = np.quantile(rng.choice(diff.to_numpy(), (5000, len(diff))).mean(1), [0.025, 0.975])
            rows.append(
                [*labels, metric, len(vals), len(diff), by_seed[metric].mean(), diff.mean(), *ci]
            )
    pd.DataFrame(
        rows, columns=group + ["metric", "pairs", "seeds", "mean", "delta", "lo", "hi"]
    ).to_csv(path / "summary.csv", index=False)
    print(df.reason.value_counts(), len(rows))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        summarize(Path(name))
