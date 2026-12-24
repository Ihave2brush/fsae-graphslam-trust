import json
from itertools import product
from time import perf_counter

import numpy as np
from scipy.stats import spearmanr

from fsae_graphslam.core import apply, initialize, optimize, rotation
from fsae_graphslam.selection import Design, scores, winner
from fsae_graphslam.simulation import center, errors, rms
from fsae_graphslam.types import Dataset


def micro(curve, seed):
    rng = np.random.default_rng(seed)
    p = center(np.arange(3.0), curve, 0)
    m = np.array([[5.0, 1.0], [6.0, -0.8]])
    rot = rotation(-p[:, 2])
    u = np.c_[apply(rot[:-1], np.diff(p[:, :2], axis=0)), np.diff(p[:, 2])]
    i = np.repeat(np.arange(3), 2)
    j = np.tile([0, 1], 3)
    obs = apply(rot[i], m[j] - p[i, :2])
    std = np.array([0.025, 0.012, 0.004])
    sigma = np.array([0.08, 0.05])
    d = Dataset(
        f"T0-{curve}-{seed}",
        np.arange(3.0) / 10,
        u + rng.normal(size=u.shape) * std,
        np.tile(np.diag(std**2), (2, 1, 1)),
        i,
        j,
        obs + rng.normal(size=obs.shape) * sigma,
        np.tile(np.diag(sigma**2), (6, 1, 1)),
        2,
        seed,
    )
    return d, (p, m)


def correlation(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return float(spearmanr(a, b).statistic)


def run(curve, seed, shift):
    d, truth = micro(curve, seed)
    x = initialize(d)
    x[:3] += shift * np.array([0, 0.2, np.deg2rad(5)])
    start = perf_counter()
    design = Design(d, x)
    setup = perf_counter() - start
    rows = {}
    comparisons = []
    for b in range(2, 7):
        start = perf_counter()
        table = design.exact(b)
        best = winner(table)
        exact_s = perf_counter() - start
        optimum = max(v[0] for v in table.values())
        for ids, score in table.items():
            y, info = optimize(d, x, ids=ids)
            rows[ids] = dict(
                ids=ids,
                score=score,
                post=scores(Design(d, y).matrix(ids)),
                rmse=[rms(v) for v in errors(d, y, truth)],
                **info,
            )
        picks = {}
        for method in ["Exact", "Greedy", "GA", "Uniform", "Random", "SQP", "Clarabel"]:
            rng = np.random.default_rng(seed)
            details = {}
            start = perf_counter()
            if method == "Exact":
                ids = best
            elif method == "Greedy":
                ids = design.greedy(b)
            elif method == "GA":
                ids = design.genetic(b, rng)
            elif method in ["Random", "Uniform"]:
                ids = design.baseline(b, rng, method == "Uniform")
            else:
                ids, details = design.relax(b, method)
                assert details["upper"] >= optimum - 1e-6 and details["violation"] < 1e-6
            duration = exact_s if method == "Exact" else perf_counter() - start
            assert ids in table
            picks[method] = dict(
                ids=ids,
                gap=optimum - table[ids][0],
                selection_s=duration,
                total_s=setup + duration + rows[ids]["seconds"],
                **details,
            )
        cross = {}
        for criterion, ids in zip(
            "DAE",
            [best, min(table, key=lambda k: table[k][1]), max(table, key=lambda k: table[k][2])],
            strict=True,
        ):
            cross[criterion] = dict(ids=ids, score=table[ids], rmse=rows[ids]["rmse"])
        comparisons.append(dict(b=b, optimum=optimum, picks=picks, cross=cross))
    valid = [r for r in rows.values() if r["reason"] in ("step", "gradient")]

    def values(key, i):
        return [r[key][i] for r in valid]

    return dict(
        dataset=d.dataset_id,
        shift=shift,
        setup=setup,
        subsets=list(rows.values()),
        comparisons=comparisons,
        failed=len(rows) - len(valid),
        ranking=[correlation(values("score", i), values("post", i)) for i in range(3)],
        spearman=[
            [correlation(values("score", i), values("rmse", j)) for j in range(3)] for i in range(3)
        ],
    )


if __name__ == "__main__":
    for case in product([0.0, 1 / 12], [11, 23, 47], [0, 1]):
        print(json.dumps(run(*case), allow_nan=False), flush=True)
