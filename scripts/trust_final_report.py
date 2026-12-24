"""Paired evaluation of sealed GN batches. No optimization."""

import gzip
import json

import numpy as np
import pandas as pd
from trust_final import ROOT, batch, run


def endpoints(folder, graphs, jobs):
    seals = json.loads((folder / "complete.json").read_bytes())
    records = []
    for graph in graphs:
        k = run.key(graph)
        bench = json.loads((folder / k / "benchmark.json").read_bytes())
        initial = None
        for name, *_ in jobs:
            ref = f"{k}/{name}.json.gz"
            blob = (folder / ref).read_bytes()
            assert run.digest(blob) == seals[ref]
            item = json.loads(gzip.decompress(blob))
            assert item["hash"] == bench["hash"] and item["graph"] == list(graph)
            v = item["value"]
            f = v["full"]
            inputs = [(x["frame"], x.get("initial")) for x in v["frames"] + [f]]
            if initial is not None:
                assert inputs == initial
            initial = inputs
            t = v["timing"]
            assert t == bench["timings"][name]
            valid = all(x["reason"] == f["reason"] for x in t["trials"])
            records.append(
                dict(
                    track=graph[0],
                    scene=graph[1],
                    seed=graph[2],
                    model=name,
                    reason=f.get("detail") or f["reason"],
                    map_cm=f.get("map", np.nan) * 100,
                    pos_cm=f.get("position", np.nan) * 100,
                    heading_deg=np.degrees(f.get("heading", np.nan)),
                    iters=f["iterations"],
                    ms=t["median_ms"] if valid else np.nan,
                    attempted=v["attempted"],
                    failed=v["numerical_failed"],
                    confirmed_m=v["confirmed_m"],
                    before_cm=v.get("before", {}).get("map", np.nan) * 100,
                )
            )
    df = pd.DataFrame(records)
    df.to_csv(folder / "endpoints.csv", index=False)
    return df


KEY = ["track", "scene", "seed"]


def paired(df, base):
    rows = []
    for name, a in df.groupby("model"):
        b = base(name)
        if name == b:
            continue
        d = a.merge(df[df.model == b], on=KEY, suffixes=("", "_ref"), validate="1:1")
        assert len(a) == len(d)
        for x in ["map_cm", "pos_cm", "ms", "confirmed_m"]:
            d["delta_" + x] = (d[x] - d[x + "_ref"]).where(d.map_cm.notna() & d.map_cm_ref.notna())
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def summarize(df, folder, base):
    diff = paired(df, base)
    diff.to_csv(folder / "paired.csv", index=False)
    for keys in (["model"], ["model", "scene"], ["model", "track"], ["model", "seed"]):
        agg = diff.groupby(keys).agg(
            n=("delta_map_cm", "count"),
            total=("model", "size"),
            map_cm=("delta_map_cm", "mean"),
            pos_cm=("delta_pos_cm", "mean"),
            time_n=("delta_ms", "count"),
            ms=("delta_ms", "median"),
            confirmed_m=("delta_confirmed_m", "mean"),
        )
        agg.to_csv(folder / ("contrast_" + keys[-1] + ".csv"))
    good = df.map_cm.notna().groupby([df[k] for k in KEY]).transform("all")
    common = (
        df[good]
        .groupby("model")
        .agg(
            common=("map_cm", "size"),
            map_cm=("map_cm", "mean"),
            pos_cm=("pos_cm", "mean"),
            p95_cm=("map_cm", lambda x: x.quantile(0.95)),
            iters=("iters", "mean"),
            timed=("ms", "count"),
            ms=("ms", "median"),
        )
    )
    totals = df.groupby("model").agg(
        success=("map_cm", "count"),
        total=("model", "size"),
        attempted=("attempted", "sum"),
        failed=("failed", "sum"),
    )
    result = totals.join(common)
    result.to_csv(folder / "summary.csv")
    print(result.round(3).to_string())


def interaction(df):
    cols = ["M5", "M5-r0-15", "M5-gamma-1.5", "M5-CAL"]
    rows = []
    for metric in ["map_cm", "pos_cm", "ms"]:
        p = df[df.map_cm.notna()].pivot(index=KEY, columns="model", values=metric)[cols].dropna()
        a, b, c, d = (p[k] for k in cols)
        rows.append(p.assign(metric=metric, midpoint=b - a, slope=c - a, interaction=d - b - c + a))
    return pd.concat(rows)


if __name__ == "__main__":
    for stage in ["sweep", "holdout"]:
        folder = ROOT / stage
        df = endpoints(folder, *batch(stage))
        if stage == "sweep":
            summarize(df, folder, lambda name: name.split("-")[0])
            interaction(df).to_csv(folder / "interaction.csv")
        else:
            summarize(df, folder, lambda _: "M5-CAL")
