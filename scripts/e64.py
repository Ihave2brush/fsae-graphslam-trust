"""Check E6.4 with dense enumeration before running paired graph comparisons."""

import sys
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
from e6 import C, config, execute, jobs, panel
from e63 import choose, compare, summary
from verify_extension import fixture

from fsae_graphslam.core import initialize
from fsae_graphslam.far_design import FarDesign
from fsae_graphslam.reliable import Reliable, risk


def verify(path):
    path.mkdir(parents=True, exist_ok=False)
    copyfile(config, path / config.name)
    records = []
    for case in ("single", "frame", "unknown"):
        d = fixture(case).d
        m = FarDesign(d, initialize(d, "median"), far=9)
        H = m.obs.toarray().reshape(m.k, 2, -1)
        best = {}
        for start in range(0, 2**m.k, 1024):
            z = (np.arange(start, start + 1024)[:, None] >> np.arange(m.k)) & 1
            z = z[np.all([z[:, g].any(1) for g in m.groups], axis=0)]
            if not len(z):
                continue
            mats = m.base.toarray() + np.einsum(
                "bi,ijk->bjk", z, H.transpose(0, 2, 1) @ H, optimize=True
            )
            D = 2 * np.log(np.linalg.cholesky(mats).diagonal(axis1=1, axis2=2)).sum(1)
            far = np.array([z[:, g] @ m.far[g] for g in m.groups])
            values = D / m.n - 0.2 * np.mean(np.maximum(0, 1 - far / 2) ** 2, axis=0)
            count = z.sum(1)
            for b in np.unique(count):
                idx = np.flatnonzero(count == b)
                j = idx[values[idx].argmax()]
                if b not in best or values[j] > best[b][0]:
                    best[b] = values[j], np.flatnonzero(z[j])
        for b, (target, exact) in sorted(best.items()):
            trace = []
            ids = m.greedy(b, trace=trace)
            current = [int(g[0]) for g in m.groups]
            for j, info, bonus in trace:
                base = m.score(current)
                options = {k: m.score(current + [k]) - base for k in range(m.k) if k not in current}
                assert (
                    abs(info + bonus - options[j]) < 1e-8
                    and options[j] >= max(options.values()) - 1e-9
                )
                current.append(j)
            rounded, cert = m.certificate(b)
            sq = m.slsqp(b)
            assert abs(m.score(exact) - target) < 1e-8 and m.score(ids) <= target + 1e-8
            assert cert["upper"] is not None and cert["upper"] >= max(sq, target) - 1e-7
            records.append(
                dict(
                    case=case,
                    b=b,
                    exact=target,
                    greedy=m.score(ids),
                    rounded=m.score(rounded),
                    slsqp=sq,
                    **cert,
                )
            )
    pd.DataFrame(records).to_csv(path / "exact.csv", index=False)
    print(len(records), "certified")
    # More than 16 candidates are needed to exercise lazy pruning.
    d = panel(1, 501)[3].data
    m = FarDesign(d, initialize(d, "median"))
    a, c = [], []
    m.greedy(m.k // 2, trace=a)
    m.greedy(m.k // 2, lazy=False, trace=c)
    np.testing.assert_allclose(a, c, atol=1e-10, rtol=0)
    pd.DataFrame(a, columns=["id", "info", "bonus"]).to_csv(path / "sequence.csv", index=False)


def select(d, x, b, name, params):
    if name == "v1":
        return Reliable(d, x, risk(d)["risk"]).greedy(b), None
    if name in ("D", "v2", "strong"):
        return FarDesign(d, x, **params).greedy(b), None
    return choose(d, x, b, name, params)


def methods(rates):
    yield "Full", 100, {}
    for r in rates:
        if r == 100:
            continue
        yield "Uniform", r, {}
        yield "Strat", r, {k: C["design"][k] for k in ("far", "quota", "gap")}
        yield "v1", r, {}
        for label, weight in zip(("D", "v2", "strong"), C["penalty"], strict=True):
            yield label, r, dict(far=C["design"]["far"], quota=C["design"]["quota"], penalty=weight)


def job(args):
    i, s = args
    data = panel(i, s)
    key = dict(scene=C["scenes"][i], seed=s)
    result = compare(data, key, "none", C["gate"], list(methods([50, 95])), select)
    d = data[3].data
    x = initialize(d, "median")
    gains = []
    for penalty in C["penalty"]:
        m = FarDesign(d, x, penalty=penalty)
        trace = []
        m.greedy(m.k // 2, trace=trace)
        gains.extend(
            dict(**key, penalty=penalty, row=j, info=info, bonus=bonus) for j, info, bonus in trace
        )
    result["marginal"] = gains
    return result


if __name__ == "__main__":
    path = Path(sys.argv[1])
    if sys.argv[2] == "verify":
        verify(path)
    else:
        summary(path, execute(path, job, jobs(C["dev"])))
