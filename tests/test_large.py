import numpy as np
import pytest

from fsae_graphslam.core import initialize
from fsae_graphslam.large import LargeDesign, logdet
from fsae_graphslam.selection import Design
from fsae_graphslam.simulation import modes, simulate, variants


def test_sparse():
    d, _ = simulate(variants[0] | dict(total_length_m=5.0), modes[1], 11)
    x = initialize(d)
    a, b = Design(d, x), LargeDesign(d, x)
    for n in [d.count, d.count + 3, len(d.obs)]:
        ids = a.greedy(n)
        assert ids == b.greedy(n)
        assert a.baseline(n, None, True) == b.uniform(n)
        assert np.allclose(a.matrix(ids), b.matrix(ids).toarray())
        assert np.isclose(logdet(b.matrix(ids)), np.linalg.slogdet(a.matrix(ids))[1])
    z = np.full(b.k, 0.5)
    val, g = b.objective(z)
    for i in range(b.k):
        delta = np.eye(b.k)[i] * 1e-5
        assert np.isclose(
            (b.objective(z + delta)[0] - b.objective(z - delta)[0]) / 2e-5, g[i], atol=1e-5
        )


def test_upper():
    pytest.importorskip("clarabel")
    d, _ = simulate(variants[0] | dict(total_length_m=4.0), modes[1], 11)
    x = initialize(d)
    a, b = Design(d, x), LargeDesign(d, x)
    n = d.count + 2
    ids, report = b.bound(n)
    assert report["upper"] >= max(v[0] for v in a.exact(n).values()) - 1e-7
    assert len(ids) == n


def test_e1_and_large_ga_agree():
    d, _ = simulate(variants[0] | dict(total_length_m=5.0), modes[1], 11)
    x = initialize(d)
    for budget in [d.count, d.count + 3, len(d.obs)]:
        assert Design(d, x).genetic(budget, np.random.default_rng(23)) == LargeDesign(d, x).genetic(
            budget, np.random.default_rng(23)
        )
