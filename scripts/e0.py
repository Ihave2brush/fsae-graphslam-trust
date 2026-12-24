"""Paired P1 comparison. Run from project root with scripts/ and src/ on path."""

import json
import math
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml
from e1 import micro
from scipy.linalg import solve
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve

from fsae_graphslam.core import initialize, linearize, optimize, unpack, wrap
from fsae_graphslam.simulation import errors, modes, rms, simulate, variants

cfg = yaml.safe_load(Path("configs/e0.yaml").read_text())
methods = ["GN", "LM", "TRF", "SciPy-LM", "GTSAM-GN", "GTSAM-LM"]


def graph_solve(d, x, ids, method):
    import gtsam as gt

    graph = gt.NonlinearFactorGraph()
    initial = gt.Values()
    p, m = unpack(d, x)
    n = len(p)
    for i, v in enumerate([*p, *m]):
        if i:
            initial.insert(i, v)

    def add(i, j, z, cov):
        # Omit pose zero entirely. Vector variables use additive world-frame increments.
        def factor(_, values, H):
            a = values.atVector(i) if i else np.zeros(3)
            b = values.atVector(j)
            c, s = math.cos(a[2]), math.sin(a[2])
            R = np.array([[c, s], [-s, c]])
            q = R @ (b[:2] - a[:2])
            r = z.copy()
            r[:2] -= q
            if j < n:
                r[2] = wrap(r[2] - b[2] + a[2])
            if H is not None:
                right = -np.eye(len(z))
                right[:2, :2] = -R
                H[int(i != 0)] = right
                if i:
                    left = np.zeros((len(z), 3))
                    left[:2, :2] = R
                    left[:2, 2] = [-q[1], q[0]]
                    if j < n:
                        left[2, 2] = 1
                    H[0] = left
            return r

        graph.add(
            gt.CustomFactor(gt.noiseModel.Gaussian.Covariance(cov), [i, j] if i else [j], factor)
        )

    for i, z in enumerate(d.odom):
        add(i, i + 1, z, d.Q[i])
    for k in ids:
        add(int(d.pose[k]), n + int(d.cone[k]), d.obs[k], d.R[k])
    algo = gt.GaussNewtonOptimizer if method == "GTSAM-GN" else gt.LevenbergMarquardtOptimizer
    params = gt.GaussNewtonParams() if method == "GTSAM-GN" else gt.LevenbergMarquardtParams()
    params.setMaxIterations(cfg["max_iterations"])
    params.setRelativeErrorTol(cfg["tol"])
    params.setAbsoluteErrorTol(cfg["tol"])
    params.setLinearSolverType("MULTIFRONTAL_CHOLESKY")
    trace = []
    params.iterationHook = lambda i, old, new: trace.append(float(new))
    solver = algo(graph, initial, params)
    result = solver.optimize()
    y = np.concatenate([result.atVector(i) for i in range(1, n + len(m))])
    return y, solver.iterations() < cfg["max_iterations"], solver.iterations(), trace, "native"


def fit(d, x, ids, method):
    tol = cfg["tol"]
    limit = cfg["max_iterations"]
    if method.startswith("GTSAM"):
        return graph_solve(d, x, ids, method)
    if method in ("GN", "LM"):
        y, info = optimize(d, x, method, ids, limit, tol)
        return (
            y,
            info["reason"] in ("gradient", "step"),
            info["iterations"],
            [a[0] for a in info["history"]],
            info["reason"],
        )
    dense = method == "SciPy-LM"
    cache = None
    trace = []

    def evaluate(y):
        nonlocal cache
        if cache is None or not np.array_equal(cache[0], y):
            cache = (y.copy(), *linearize(d, y, ids))
        return cache[1:]

    def fun(y):
        r, _ = evaluate(y)
        trace.append(float(r @ r / 2))
        return r

    def jac(y):
        J = evaluate(y)[1]
        return J.toarray() if dense else J

    options = {} if dense else dict(tr_options={"atol": 1e-12, "btol": 1e-12})
    result = least_squares(
        fun,
        x,
        jac=jac,
        method="lm" if dense else "trf",
        x_scale="jac",
        max_nfev=limit,
        gtol=tol,
        ftol=tol,
        xtol=tol,
        **options,
    )
    return result.x, result.success, result.nfev, trace, result.message


def cases():
    for seed in cfg["seeds"]:
        for variant in [variants[0], variants[3]]:
            d, truth = simulate(variant, modes[1], seed)
            for fraction in cfg["fractions"]:
                first = np.unique(d.cone, return_index=True)[1]
                rest = np.setdiff1d(np.arange(len(d.obs)), first)
                budget = max(len(first), round(fraction * len(d.obs)))
                ids = np.sort(
                    np.r_[
                        first, np.random.default_rng(seed).permutation(rest)[: budget - len(first)]
                    ]
                )
                yield "budget", d, truth, ids, 0, 1, fraction
        for level, noise in product(range(len(cfg["offsets_m_deg"])), cfg["noise"]):
            spec = variants[3] | dict(total_length_m=29 / 3, entry_straight_m=2)
            d, truth = simulate(spec, modes[1], seed)
            clean, _ = simulate(spec, modes[1], seed, False)
            d.odom = clean.odom + noise * (d.odom - clean.odom)
            d.obs = clean.obs + noise * (d.obs - clean.obs)
            yield "stress", d, truth, np.arange(len(d.obs)), level, noise, 1
    for size in cfg["sizes"]:
        if size == 3:
            d, truth = micro(1 / 12, 11)
        else:
            d, truth = simulate(variants[0] | dict(total_length_m=(size - 1) / 3), modes[1], 11)
        yield "size", d, truth, np.arange(len(d.obs)), 0, 1, 1


def linear_test(d, x, ids):
    r, J = linearize(d, x, ids)
    H = (J.T @ J).tocsc()
    g = J.T @ r
    answer = {}
    for kind in ["sparse", "dense"]:
        times = []
        for _ in range(4):
            t = perf_counter()
            step = spsolve(H, -g) if kind == "sparse" else solve(H.toarray(), -g, assume_a="pos")
            times.append(perf_counter() - t)
        answer[kind] = times[1:]
        answer[kind + "_residual"] = float(np.linalg.norm(H @ step + g, np.inf))
    if len(x) < 600:
        answer["condition"] = float(np.linalg.cond(H.toarray()))
    return answer


def benchmark():
    for index, (group, d, truth, ids, level, noise, fraction) in enumerate(cases()):
        x = initialize(d)
        dy, deg = cfg["offsets_m_deg"][level]
        x[:3] += np.array([0, dy, np.deg2rad(deg)])
        size = len(d.time_s)
        row = dict(
            index=index,
            group=group,
            dataset=d.dataset_id,
            n=size,
            dim=len(x),
            level=level,
            noise=noise,
            fraction=fraction,
            ids=ids.tolist(),
            K=len(d.obs),
            L=d.count,
        )
        if group == "size":
            row["linear"] = linear_test(d, x, ids)
        active = methods if size <= 151 else ["GN", "LM"]
        records = {m: [] for m in active}
        repeats = 1 if group == "stress" else cfg["repeats"]
        for rep in range(repeats):
            shift = (index + rep) % len(active)
            for name in active[shift:] + active[:shift]:
                t = perf_counter()
                try:
                    y, ok, it, history, reason = fit(d, x, ids, name)
                    dt = perf_counter() - t
                    r, J = linearize(d, y, ids)
                    err = errors(d, y, truth)
                    recovery = max(float(abs(a).max()) for a in err)
                    record = dict(
                        seconds=dt,
                        ok=bool(ok),
                        iterations=it,
                        reason=reason,
                        cost=float(r @ r / 2),
                        grad=float(np.linalg.norm(J.T @ r, np.inf)),
                        rmse=[rms(a) for a in err],
                        max_error=recovery,
                        history=history,
                    )
                    json.dumps(record, allow_nan=False)
                except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                    record = dict(ok=False, reason=str(exc), seconds=perf_counter() - t)
                records[name].append(record)
        best = min(v["cost"] for runs in records.values() for v in runs if "cost" in v)
        for runs in records.values():
            for v in runs:
                v["pass"] = (
                    v["ok"]
                    and v["cost"] - best <= cfg["cost_tolerance"] * max(1, best)
                    and (noise != 0 or v["max_error"] < 1e-6)
                )
        print(json.dumps(dict(**row, records=records), allow_nan=False), flush=True)


if __name__ == "__main__":
    d, _ = micro(1 / 12, 11)
    for method in methods:
        fit(d, initialize(d), np.arange(6), method)
    benchmark()
