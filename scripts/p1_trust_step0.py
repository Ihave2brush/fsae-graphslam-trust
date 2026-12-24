"""Deterministic P1 trust verification. Run from the project root."""

import json
from pathlib import Path

import numpy as np
import scipy
import yaml
from scipy.optimize import least_squares

from fsae_graphslam.core import initialize, linearize, unpack, wrap
from fsae_graphslam.observations import nominal
from fsae_graphslam.simulation import modes
from fsae_graphslam.trust import MODELS, Loss, optimize_trust, solve_box, sqp_problem
from fsae_graphslam.types import Dataset

PARAMS = yaml.safe_load(Path("configs/p1_trust_step0.yaml").read_text())


def fixture(case):
    pose = np.repeat(np.arange(4), 2)
    cone = np.tile([0, 1], 4)
    obs = np.tile([[13.0, 1.5], [16.5, 1.5]], (4, 1))
    obs[:, 0] -= pose
    count = 2
    if case == "wrong":
        cone[0] = 1
    if case == "singleton":
        cone[0] = 2
        count = 3
    return Dataset(
        case,
        np.arange(4),
        np.tile([1.0, 0, 0], (3, 1)),
        np.tile(np.diag([0.05, 0.05, 0.01]) ** 2, (3, 1, 1)),
        pose,
        cone,
        obs,
        nominal(obs, modes[1]),
        count,
    )


def errors(d, x, ref):
    p, m = unpack(d, x)
    t, landmarks = unpack(d, ref)
    return dict(
        position=np.linalg.norm(p[:, :2] - t[:, :2], axis=1).max(),
        yaw=np.abs(wrap(p[:, 2] - t[:, 2])).max(),
        map=np.linalg.norm(m - landmarks, axis=1).max(),
    )


def verify(case, model):
    d = fixture(case)
    x0 = initialize(d, "median") + np.linspace(-0.004, 0.004, 13)
    n, cut = len(x0), 3 * len(d.odom)
    loss = Loss.prepare(d.obs, model, **PARAMS)
    gm = model in ("M4", "M4b", "M5")
    phi = loss.scale

    parts, joint, augment = sqp_problem(d, x0, loss)

    def cost(x):
        return loss.terms(linearize(d, x)[0], cut)[0]

    def transformed(x):
        r, _, q, s = parts(x)
        factor = s if gm else phi
        if model in ("M2", "M2b"):
            factor = np.ones_like(q)
            mask = q > 4 * phi
            delta = 2 * np.sqrt(phi[mask])
            factor[mask] = delta * (2 * np.sqrt(q[mask]) - delta) / q[mask]
        return np.r_[r[:cut], np.sqrt(factor).repeat(2) * r[cut:]]

    start = augment(x0)
    f, g = joint(start)
    h = 1e-5
    fd = np.array(
        [
            (cost(x0 - 2 * v) - 8 * cost(x0 - v) + 8 * cost(x0 + v) - cost(x0 + 2 * v)) / (12 * h)
            for v in h * np.eye(n)
        ]
    )
    gap = max(abs(fd - g[:n]))
    assert abs(f - cost(x0)) < 1e-12 and gap < 1e-7, (case, model, gap)
    ref = least_squares(transformed, x0, method="trf", ftol=1e-13, xtol=1e-13, gtol=1e-12)
    sq = solve_box(joint, start, n)
    assert ref.success and sq.success, (case, model, sq.message, ref.message)
    truth = (np.arange(1, 4)[:, None] * [1.0, 0, 0]).ravel()
    truth = np.r_[truth, 13.0, 1.5, 16.5, 1.5]
    results = {}
    for method in ("GN", "LM", "SLSQP", "trf"):
        if method in ("GN", "LM"):
            x, info = optimize_trust(d, x0, model, PARAMS, method)
            assert info["reason"] in ("gradient", "step"), (case, model, method, info["reason"])
            for row in info["history"]:
                if "accepted" in row:
                    assert row["accepted"] == (row["trial"] < row["cost"])
        else:
            sol = sq if method == "SLSQP" else ref
            x = sol.x[:n]
            info = dict(reason=sol.message, evaluations=sol.nfev)
        z = sq.x if method == "SLSQP" else augment(x)
        value, grad = joint(z)
        delta = errors(d, x, ref.x)
        r, _, _, s = parts(x)
        w = loss.terms(r, cut)[1]
        if gm:
            s = z[n:]
            w = s * s
            grad[n:] = s - np.clip(s - grad[n:], 0, 1)
            info.update(s_gap=max(abs(s - parts(x)[3])), s=s.tolist())
            if method == "SLSQP":
                # Explicit inequalities expose both sets of box multipliers in SciPy >=1.16.
                lower, upper = np.split(sq.multipliers, 2)
                info.update(
                    lower=lower.tolist(),
                    upper=upper.tolist(),
                    stationarity=max(abs(joint(z)[1][n:] - lower + upper)),
                    complementarity=max(max(abs(lower * s)), max(abs(upper * (1 - s)))),
                )
                assert min(s) >= -1e-12 and max(s) <= 1 + 1e-12
        info.update(
            cost=value,
            cost_gap=abs(value - ref.cost),
            vs_trf=delta,
            projected_gradient=max(abs(grad)),
            weights=w.tolist(),
            state=x.tolist(),
        )
        if case == "clean":
            info["recovery"] = errors(d, x, truth)
            assert max(info["recovery"].values()) < 1e-6
            if gm:
                assert max(abs(1 - s)) < 1e-6
        results[method] = info
    return dict(
        case=case, model=model, gradient_gap=gap, joint_gap=abs(f - cost(x0)), methods=results
    )


def main():
    print(json.dumps(dict(numpy=np.__version__, scipy=scipy.__version__, params=PARAMS)))
    for case in ("clean", "wrong"):
        for model in MODELS:
            result = verify(case, model)
            print(json.dumps(result, allow_nan=False), flush=True)
            for info in result["methods"].values():
                assert info["cost_gap"] < 1e-8 and max(info["vs_trf"].values()) < 1e-6
    d = fixture("wrong")
    x0 = initialize(d, "median") + np.linspace(-5, 5, 13)
    _, stress = optimize_trust(d, x0, "M5", PARAMS)
    print(json.dumps(dict(case="rejection", **stress)))
    assert stress["rejected"] > 0
    d = fixture("singleton")
    x, info = optimize_trust(d, initialize(d, "median"), "M5", PARAMS)
    r = linearize(d, x)[0]
    weight = Loss.prepare(d.obs, "M5", **PARAMS).terms(r, 9)[1][0]
    assert info["reason"] == "gradient" and weight == 1 and np.all(r[9:11] == 0)
    print(json.dumps(dict(case="singleton", weight=weight, residual=r[9:11].tolist())))


if __name__ == "__main__":
    main()
