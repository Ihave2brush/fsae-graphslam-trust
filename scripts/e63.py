"""Rebuild every prefix. Truth and station labels enter only the evaluator."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from bridge import metrics
from e6 import C, execute, good, jobs, panel
from timeline import evaluate

from fsae_graphslam.core import initialize, optimize, unpack
from fsae_graphslam.gate import gate
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.lookahead import budget, reliable_range, stratified
from fsae_graphslam.observations import prefix


def strategies():
    yield "Full", 100, {}
    for rate in C["rates"]:
        if rate == 100:
            continue
        yield "Uniform", rate, {}
        base = {k: C["design"][k] for k in ("far", "quota", "gap")}
        yield "Strat", rate, base
        if rate == 50:
            for key in base:
                for value in C[key]:
                    if value != base[key]:
                        yield key + str(value), rate, base | {key: value}


def choose(d, x, b, name, params):
    if b == len(d.obs):
        return np.arange(b), None
    if name == "Uniform":
        return LargeDesign(d).uniform(b), None
    return stratified(d, b, **params)


def compare(data, key, kind, opts, methods, selector=choose):
    raw, t, geo, v = data
    steps = sorted(set(range(0, len(raw.time_s), C["stride"])) | {len(raw.time_s) - 1})
    rows = []
    errors = []
    histories = {s: {} for s, r, p in methods}
    for index, f in enumerate(steps):
        u = prefix(v, f + 1)
        delta = geo[1] // 2 * geo[2] - geo[0][f]
        visible = raw.cone[raw.pose == f]
        visible = visible[delta[visible] > 0]
        if u is None:
            for name, rate, _ in methods:
                for j in visible:
                    histories[name].setdefault((rate, j), [None] * len(steps))[index] = (
                        delta[j],
                        np.inf,
                    )
            rows.append(dict(**key, gate=kind, frame=f, reason="timeline"))
            continue
        tic = perf_counter()
        d, keep, score, flag = gate(u.data, kind, **opts)
        gate_s = perf_counter() - tic
        k = len(u.rows)
        tic = perf_counter()
        x = initialize(d, "median") if d is not None else None
        init_s = perf_counter() - tic
        full_row = full_err = None
        for name, rate, params in methods:
            req, b, status = budget(k, len(keep), u.data.count, rate, d is not None)
            if name == "Full" and d is not None:
                status = "full"
            label = dict(**key, gate=kind, method=name, rate=rate)
            row = dict(
                **label,
                frame=f,
                last=f == steps[-1],
                K=k,
                KA=len(keep),
                L=u.data.count,
                requested=req,
                b=b,
                status=status,
                gate_s=gate_s,
                init_s=init_s,
                reason=status,
            )
            err = np.full(len(t[1]), np.inf)
            if status == "gate_capped":
                assert full_row is not None
                row = full_row | label | dict(requested=req, status=status)
                err = full_err
            elif b is not None:
                tic = perf_counter()
                ids, missing = selector(d, x, b, name, params)
                sel_s = perf_counter() - tic
                ids = np.asarray(ids, dtype=int)
                assert len(np.unique(ids)) == b and np.unique(d.cone[ids]).size == d.count
                tic = perf_counter()
                y, info = optimize(d, x, ids=ids, huber=C["huber"], max_iter=240)
                solve_s = perf_counter() - tic
                row.update(
                    reason=info["reason"],
                    steps=info["iterations"],
                    missing=missing,
                    select_s=sel_s,
                    solve_s=solve_s,
                    total_s=gate_s + init_s + sel_s + solve_s,
                    mask=np.packbits(np.isin(np.arange(k), keep[ids])).tobytes().hex(),
                )
                if info["reason"] in good:
                    truth = t[0][: f + 1], t[1][u.landmarks]
                    row.update(metrics(d, truth, y))
                    # Gate retains all landmark IDs and their local numbering.
                    row["look"] = evaluate(raw, t, geo, u, f, y)["look"]
                    err[u.landmarks] = np.linalg.norm(unpack(d, y)[1] - truth[1], axis=1)
            for lo in (5, 10, 15):
                group = visible[(delta[visible] >= lo) & (delta[visible] < lo + 5)]
                ok = group[np.isfinite(err[group])]
                row[f"visible{lo}"] = len(group)
                row[f"estimated{lo}"] = len(ok)
                row[f"missed{lo}"] = sum(
                    ~np.isin(group, u.landmarks[u.data.cone[u.data.pose == f]])
                )
                row[f"rmse{lo}"] = np.sqrt(np.mean(err[ok] ** 2)) if len(ok) else np.nan
            if name == "Full":
                full_row, full_err = row, err
            rows.append(row)
            for j in visible:
                history = histories[name].setdefault((rate, j), [None] * len(steps))
                history[index] = (delta[j], err[j])
    for name, cones in histories.items():
        for (rate, j), history in cones.items():
            for eps in C["tolerances"]:
                for q in C["confirm"]:
                    errors.append(
                        dict(
                            **key,
                            gate=kind,
                            method=name,
                            rate=rate,
                            cone=j,
                            opportunities=sum(x is not None for x in history),
                            estimated=sum(x is not None and np.isfinite(x[1]) for x in history),
                            tol=eps,
                            q=q,
                            **reliable_range(history, eps, q),
                        )
                    )
    return dict(raw=rows, ranges=errors)


def job(args):
    i, seed = args
    return compare(
        panel(i, seed), dict(scene=C["scenes"][i], seed=seed), "none", C["gate"], list(strategies())
    )


def summary(path, tables):
    raw = tables["raw"]
    ranges = tables["ranges"]
    groups = (["case"] if "case" in raw else []) + ["gate", "method", "rate"]
    raw[raw["last"].eq(True)].groupby(groups).agg(
        n=("seed", "size"),
        success=("position", "count"),
        position=("position", "mean"),
        heading=("heading", "mean"),
        map=("map", "mean"),
        total_s=("total_s", "mean"),
    ).to_csv(path / "summary.csv")
    ranges["conditional"] = ranges.start.where(ranges.confirmed)
    ranges.groupby(groups + ["tol", "q"]).agg(
        n=("cone", "size"),
        success=("confirmed", "mean"),
        median=("start", "median"),
        p25=("start", lambda x: x.quantile(0.25)),
        confirmed_m=("confirmed_m", "median"),
        conditional=("conditional", "median"),
        relapse=("relapse", "mean"),
        follow=("relapse", "count"),
    ).to_csv(path / "ranges.csv")
    raw.groupby(groups)[["look", "rmse5", "rmse10", "rmse15"]].mean().to_csv(path / "bands.csv")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    summary(path, execute(path, job, jobs(C["dev"])))
