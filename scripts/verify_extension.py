"""Independent dense exact enumeration; no future data used by risk scoring."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fsae_graphslam.core import initialize
from fsae_graphslam.observations import nominal
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes
from fsae_graphslam.types import Dataset


def fixture(case):
    i, j = np.repeat(np.arange(5), 3), np.tile(np.arange(3), 5)
    if case == "unknown":
        i, j = np.insert(i, 12, 3), np.insert(j, 12, 3)
    y = np.array([[7.0, 1.0], [9.0, -1.0], [12.0, 2.0], [15.0, 1.0]])[j]
    y[:, 0] -= i
    y[9 : 10 if case == "single" else 12, 0] += 2.0
    d = Dataset(
        case,
        np.arange(5) / 10,
        np.tile([1.0, 0, 0], (4, 1)),
        np.tile(np.diag([0.001, 0.001, 0.00001]), (4, 1, 1)),
        i,
        j,
        y,
        nominal(y, modes[1]),
        int(max(j) + 1),
    )
    a = risk(d)
    assert np.all(a["risk"][:9] == 0.5) and a["risk"][9] > 0.9
    if case == "unknown":
        assert a["risk"][12] > 0.9 and np.isnan(a["individual"][12])
    return Reliable(d, initialize(d, "median"), a["risk"])


def exact(model):
    k = model.k
    H = model.obs.toarray().reshape(k, 2, -1)
    terms = H.transpose(0, 2, 1) @ H
    best = {}
    for start in range(0, 2**k, 1024):
        z = (np.arange(start, start + 1024)[:, None] >> np.arange(k)) & 1
        z = z[np.all([z[:, group].any(axis=1) for group in model.groups], axis=0)]
        if not len(z):
            continue
        mats = model.base.toarray() + np.einsum("bi,ijk->bjk", z, terms, optimize=True)
        D = 2 * np.log(np.linalg.cholesky(mats).diagonal(axis1=1, axis2=2)).sum(axis=1)
        c = np.array([(z[:, group] * model.w[group]).max(axis=1) for group in model.groups])
        deficit = np.maximum(0, 1 - c / model.target) ** 2
        counts = z.sum(axis=1)
        values = (
            D / model.n - model.far * deficit.mean(axis=0) - model.penalty * (z @ model.a) / counts
        )
        for b in np.unique(counts):
            rows = np.flatnonzero(counts == b)
            idx = rows[values[rows].argmax()]
            if b not in best or values[idx] > best[b][0]:
                best[int(b)] = (values[idx], np.flatnonzero(z[idx]).tolist())
    return best


def main(out):
    results = []
    for case in ("single", "frame", "unknown"):
        m = fixture(case)
        for b, (value, ids) in sorted(exact(m).items()):
            assert abs(value - m.score(ids)) < 1e-8
            g = m.greedy(b)
            assert g == m.greedy(b, lazy=False)
            rounded, cert = m.certificate(b)
            sq = m.slsqp(b)
            methods = dict(
                greedy=g,
                safe=m.greedy(b, safe=True),
                exchange=m.exchange(g),
                rounded=rounded,
                ga=m.genetic(b, np.random.default_rng(101)),
            )
            gaps = {key: value - m.score(x) for key, x in methods.items()}
            assert min(gaps.values()) >= -1e-8 and sq >= value - 1e-6
            assert cert["upper"] is None or cert["upper"] >= max(value, sq) - 1e-6
            results.append(dict(case=case, b=b, exact=value, ids=ids, slsqp=sq, **gaps, **cert))
    (out / "exact.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, case in zip(axes, ("single", "frame", "unknown"), strict=True):
        rows = [r for r in results if r["case"] == case]
        for key in gaps:
            ax.plot([r["b"] for r in rows], [r[key] for r in rows], ".-", label=key)
        ax.set(title=case, xlabel="Retained factors")
    axes[0].set_ylabel("Exact minus selected score")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(out / "gaps.png")
    print(len(results), "budgets, certified", sum(r["upper"] is not None for r in results))
    for k in (*gaps, "gap"):
        print(k, max(r[k] for r in results))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
