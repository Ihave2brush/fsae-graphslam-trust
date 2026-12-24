"""Read-only P1 Trust diagnostics from original sealed records."""

import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import p1_cal_full as cal
import pandas as pd
from trust_final import CFG, ROOT, run

OUT = ROOT / "archive"
BANDS = ["1.5", "5", "10", "15"]


@lru_cache(None)
def index(path):
    return json.loads(path.read_bytes())


def read_record(row):
    stage, track, scene, seed, method, model, reason = row
    key = run.key((track, scene, seed))
    base = cal.FORMAL / stage
    original = base / key / "index.json"
    assert run.digest(original.read_bytes()) == index(base / "complete.json")[key]
    meta = json.loads(original.read_bytes())
    if model.endswith("-CAL"):
        screen = cal.gm if model == "M5-CAL" else cal.huber
        source = next(name for name, m, a, _ in screen.JOBS if method == a)
        ref = f"{key}/{source}.json.gz"
        if (track, scene, seed) in screen.GRAPHS:
            path = screen.ROOT / "data/graphs" / ref
            expected = index(screen.ROOT / "tables/hashes.json")["graphs/" + ref]
        else:
            path = cal.ROOT / stage / ref
            expected = index(cal.ROOT / stage / "complete.json")[ref]
    else:
        ref = f"{stage}/{key}/{model}-{method}-fixed.json.gz"
        path = cal.FORMAL / ref
        expected = meta["files"][ref]
    raw = path.read_bytes()
    assert run.digest(raw) == expected
    obj = json.loads(gzip.decompress(raw))
    assert obj["hash"] == meta["hash"] and obj["graph"] == [track, scene, seed]
    v = obj["value"]
    f = v["full"]
    assert reason == (f.get("detail") or f["reason"])
    h = f["history"]
    last = h[-1] if h else {}
    info = dict(
        file=str(path),
        gradient=last.get("gradient"),
        rejected=f["rejected"],
        equal=last.get("rejection") == "equal",
        damping=last.get("damping"),
        last_step=last.get("step_inf"),
        cost=last.get("cost"),
        delta10=last["cost"] - h[-11]["cost"] if len(h) > 10 else None,
    )
    for attr in ("success", "relapse", "revisit_success", "physical_count", "revisit_count"):
        info[attr] = v[attr]
    for band in BANDS:
        groups = [x["groups"][band] for x in v["frames"] + [f]]
        info["estimated_" + band] = sum(x["estimated"] for x in groups)
        info["visible_" + band] = sum(x["n"] for x in groups)
        info["sse_" + band] = sum(x["estimated"] * (x["rmse"] or 0) ** 2 for x in groups)
    return info


def summarize(d):
    keys = ["method", "model"]
    out = d.groupby(keys).agg(
        n=("model", "size"),
        confirmed_m=("confirmed_m", "median"),
        confirmed_n=("confirmed_m", "count"),
        success=("success", "mean"),
        relapse=("relapse", "mean"),
        relapse_n=("relapse", "count"),
        revisit=("revisit_success", "mean"),
        revisit_n=("revisit_success", "count"),
    )
    for b in BANDS:
        g = d.groupby(keys)
        n = g["estimated_" + b].sum()
        out["rmse_cm_" + b] = 100 * np.sqrt(g["sse_" + b].sum() / n)
        out["estimated_" + b] = n
        out["opportunities_" + b] = g["visible_" + b].sum()
    return out


def main():
    OUT.mkdir(exist_ok=True)
    d = pd.read_csv(cal.ROOT / "combined/endpoints.csv")
    assert len(d) == 18000
    keys = ["stage", "track", "scene", "seed", "method", "model", "reason"]
    assert not d.duplicated(keys[:-1]).any()
    with ProcessPoolExecutor(CFG["workers"]) as pool:
        rows = []
        for i, record in enumerate(
            pool.map(read_record, d[keys].itertuples(index=False, name=None), chunksize=6), 1
        ):
            rows.append(record)
            if i % 1000 == 0:
                print(i, flush=True)
    table = pd.concat([d, pd.DataFrame(rows)], axis=1)
    table.to_csv(OUT / "audit.csv", index=False)
    summarize(table).to_csv(OUT / "ranges.csv")
    pd.concat({s: summarize(g) for s, g in table.groupby("scene")}, names=["scene"]).to_csv(
        OUT / "ranges_scene.csv"
    )
    cap = table[table.reason == "damping_cap"].copy()
    for tol in (1e-9, 1e-6, 1e-5, 1e-4):
        cap[str(tol)] = cap.equal & (cap.gradient < tol)
    cap.groupby("model").agg(
        {"reason": "size", "equal": "sum", **{str(t): "sum" for t in (1e-9, 1e-6, 1e-5, 1e-4)}}
    ).to_csv(OUT / "cap.csv")
    print(len(cap), cap.equal.sum(), cap["1e-05"].sum())
    failed = table[(table.method == "GN") & table.map_cm.isna()]
    failed.to_csv(OUT / "gn_failed.csv", index=False)
    traces = []
    for scene in ("drift", "mixed"):
        group = failed[(failed.model == "M5-CAL") & (failed.scene == scene)]
        for _, r in (
            group.sort_values("gradient")
            .iloc[[len(group) // 2, -1] if scene == "mixed" else [-1]]
            .iterrows()
        ):
            f = json.load(gzip.open(r.file))["value"]["full"]
            for i, h in enumerate(f["history"]):
                traces.append(
                    dict(
                        track=r.track,
                        scene=scene,
                        seed=r.seed,
                        iteration=i,
                        cost=h["cost"],
                        gradient=h["gradient"],
                        step=h.get("step_inf"),
                    )
                )
    pd.DataFrame(traces).to_csv(OUT / "gn_traces.csv", index=False)
    small = []
    for source in (cal.gm, cal.huber):
        for path in (source.ROOT / "data/short").glob("*.json.gz"):
            obj = json.load(gzip.open(path))
            for r in obj["rows"]:
                small.append(
                    dict(
                        model=source.JOBS[0][1],
                        graph=path.stem,
                        frames=r["frames"],
                        method=r["method"],
                        reason=r["reason"],
                        cost=r.get("cost")
                        if r["reason"] in ("success", "step", "gradient")
                        else None,
                    )
                )
    sqp = pd.DataFrame(small).pivot(
        index=["model", "graph", "frames"], columns="method", values="cost"
    )
    sqp["gap"] = (sqp.GN - sqp.SLSQP).abs()
    sqp.to_csv(OUT / "sqp.csv")
    print(sqp.groupby("model").gap.agg(["count", "max"]))


if __name__ == "__main__":
    main()


def diagnostic_tables():
    import matplotlib.pyplot as plt
    from trust_final_report import paired

    d = pd.read_csv(OUT / "audit.csv")
    rows = []
    for method, g in d.groupby("method"):
        pairs = paired(g, lambda _: "M5-CAL")
        for name, a in pairs.groupby("model"):
            z = a.dropna(subset=["delta_map_cm"])
            keep = z[(z.map_cm <= 30) & (z.map_cm_ref <= 30)]
            rows.append(
                dict(
                    method=method,
                    model=name,
                    success=a.map_cm.count(),
                    above30=(a.map_cm > 30).sum(),
                    paired=len(z),
                    delta_cm=z.delta_map_cm.mean(),
                    retained=len(keep),
                    trimmed_delta_cm=keep.delta_map_cm.mean(),
                    close=(z.delta_map_cm.abs() < 1).sum(),
                    reference_above30=(a.map_cm_ref > 30).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "tails.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    traces = pd.read_csv(OUT / "gn_traces.csv")
    for (track, scene, seed), g in traces.groupby(["track", "scene", "seed"]):
        label = f"{track.split('-')[0]} / {scene} / {seed}"
        axes[0].plot(g.iteration, g.cost / g.cost.iloc[0], label=label)
        axes[1].semilogy(g.iteration, g.gradient)
    axes[0].legend(fontsize=8)
    for ax, title in zip(axes, ["Cost / initial cost", "Gradient infinity norm"], strict=True):
        ax.set(xlabel="GN iteration", ylabel=title)
        ax.grid(alpha=0.2)
    fig.savefig(OUT / "failure.pdf")
    plt.close(fig)


if __name__ == "__main__":
    diagnostic_tables()
