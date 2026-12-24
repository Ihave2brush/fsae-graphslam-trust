"""Paired, seed-blocked E6.5 report, strict budgets separate from capped diagnostics."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sc = ["case", "scene", "seed"]
method = ["gate", "method", "rate"]
keys = sc + method
metrics = ["position", "heading", "map", "look", "success", "failure", "total_s"]


def paired(p, data, config):
    base = data.query("gate=='none' and method=='Full'")
    x = data.merge(base[sc + metrics], on=sc, suffixes=("", "_ref"), validate="many_to_one")
    x["look_ref"] = x.matched_ref
    for col in metrics:
        x["delta_" + col] = x[col] - x[col + "_ref"]
    x.to_csv(p / "paired.csv", index=False)
    rows = []
    for label, g in x.groupby(["case", *method]):
        row = dict(zip(["case", *method], label, strict=True))
        row["graphs"] = len(g)
        row["complete"] = g.complete.all() and len(g) == 9
        for col in metrics:
            delta = "delta_" + col
            seeds = g.groupby("seed")[delta].mean().dropna()
            row[col] = g[col].mean()
            row["pairs_" + col] = g[delta].count()
            row[delta] = seeds.mean()
            if len(seeds):
                a = seeds.to_numpy()
                boot = np.array(np.meshgrid(*([a] * len(a)))).reshape(len(a), -1).mean(0)
                row["lo_" + col], row["hi_" + col] = np.quantile(boot, [0.025, 0.975])
        row["quality"] = bool(
            row["complete"]
            and all(
                row["pairs_" + k] == 9
                and (1 if k not in ("look", "success") else -1) * row["delta_" + k] <= limit
                for k, limit in config["margins"].items()
            )
        )
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(p / "summary.csv", index=False)
    results = table.groupby(method).agg(
        cases=("case", "size"),
        complete=("complete", "sum"),
        quality=("quality", "sum"),
        delta_s=("delta_total_s", "mean"),
    )
    results["candidate"] = (results.quality == 7) & (results.delta_s < 0)
    results.to_csv(p / "screen.csv")
    print(results[results.quality >= 5])


def report(p):
    config = yaml.safe_load((p / "v2_sandbox.yaml").read_text())["frozen"]
    d = pd.read_csv(p / "raw.csv.gz", dtype={"mask": str})
    r = pd.read_csv(p / "ranges.csv.gz")
    assert len(pd.read_csv(p / "exposure.csv.gz")) == 63
    d = d[d.method.notna()].copy()
    assert not d.duplicated(keys + ["frame"]).any()
    assert len(d[d["last"].eq(True)]) == 63 * 39
    d["capped"] = d.status.eq("gate_capped")
    d["failed"] = ~d.reason.isin(["step", "gradient"])
    d["retained"] = d.b / d.K
    d["retained_gate"] = d.b / d.KA
    d["strict"] = d.status.isin(["strict", "full"])
    print(d.groupby(["status", "reason"]).size())
    assert (d.loc[d.capped, "b"] == d.loc[d.capped, "KA"]).all()
    for row in d[d.b.notna()].itertuples():
        mask = np.unpackbits(np.frombuffer(bytes.fromhex(row.mask), dtype=np.uint8))
        assert mask.sum() == row.b and mask[int(row.K) :].sum() == 0
    d[d.failed | ~d.strict].to_csv(p / "exceptions.csv.gz", index=False)
    d.groupby(["case", *method]).agg(
        n=("frame", "size"),
        capped=("capped", "sum"),
        strict=("strict", "sum"),
        failed=("failed", "sum"),
        retained=("retained", "mean"),
        retained_gate=("retained_gate", "mean"),
    ).to_csv(p / "budgets.csv")
    d[d["last"].eq(True)].groupby(["case", *method, "status"]).agg(
        n=("seed", "size"),
        success=("position", "count"),
        position=("position", "mean"),
        heading=("heading", "mean"),
        map=("map", "mean"),
        gate_s=("gate_s", "mean"),
        init_s=("init_s", "mean"),
        select_s=("select_s", "mean"),
        solve_s=("solve_s", "mean"),
        total_s=("total_s", "mean"),
    ).to_csv(p / "final.csv")
    bands = []
    for lo in (5, 10, 15):
        x = d[d.strict].copy()
        x["square"] = x[f"rmse{lo}"] ** 2 * x[f"estimated{lo}"]
        band = (
            x.groupby(["case", *method])
            .agg(
                visible=(f"visible{lo}", "sum"),
                estimated=(f"estimated{lo}", "sum"),
                missing=(f"missed{lo}", "sum"),
                square=("square", "sum"),
            )
            .reset_index()
        )
        band["rmse"] = np.sqrt(band.square / band.estimated)
        band["coverage"] = band.estimated / band.visible
        bands.append(band.assign(lower_m=lo))
    pd.concat(bands).to_csv(p / "bands.csv", index=False)
    status = (
        d.groupby(keys)
        .agg(complete=("strict", "all"), failure=("failed", "mean"), capped=("capped", "sum"))
        .reset_index()
    )
    r = r.merge(status, on=keys, validate="many_to_one")
    r["conditional"] = r.start.where(r.confirmed)
    r["unconfirmed"] = np.select(
        [r.confirmed, r.opportunities < r.q, r.estimated < r.q],
        ["confirmed", "few_opportunities", "few_estimates"],
        default="no_stable_run",
    )
    r.groupby(["case", *method, "complete", "tol", "q"]).agg(
        n=("cone", "size"),
        success=("confirmed", "mean"),
        median=("start", "median"),
        p25=("start", lambda x: x.quantile(0.25)),
        confirmation=("confirmed_m", "median"),
        conditional=("conditional", "median"),
        follow=("relapse", "count"),
        relapse=("relapse", "mean"),
        lost=("loss", "mean"),
    ).to_csv(p / "ranges.csv")
    r.groupby(["case", *method, "tol", "q", "unconfirmed"]).size().to_csv(p / "reasons.csv")
    success = (
        r[(r.q == config["confirm"]) & (r.tol == config["tolerance"])]
        .groupby(keys)
        .confirmed.mean()
    )
    ref = d.query("gate=='none' and method=='Full'")[sc + ["frame", "look"]]
    views = d[d.strict].merge(ref, on=sc + ["frame"], suffixes=("", "_ref"), validate="many_to_one")
    common = (
        views.dropna(subset=["look", "look_ref"])
        .groupby(keys)
        .agg(
            look=("look", "mean"),
            matched_ref=("look_ref", "mean"),
            frames=("frame", "size"),
        )
    )
    final = d[d["last"].eq(True) & d.strict][keys + ["position", "heading", "map", "total_s"]]
    data = (
        status.merge(final, on=keys, how="left")
        .join(common, on=keys)
        .join(success.rename("success"), on=keys)
    )
    data.loc[~data.complete, "success"] = np.nan
    paired(p, data, config)


if __name__ == "__main__":
    report(Path(sys.argv[1]))
