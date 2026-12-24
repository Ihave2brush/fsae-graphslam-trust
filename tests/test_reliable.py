import numpy as np

from fsae_graphslam.core import initialize
from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes, simulate, variants


def test_design():
    v, _ = generate(simulate(variants[0], modes[1], 101)[0], modes[1], outlier=0.1)
    p = prefix(v, 10).data
    a = risk(p)
    assert np.allclose(a["risk"], risk(v.data)["risk"][: len(p.obs)])
    assert np.all(a["risk"][a["count"] < 3] >= 0.5)
    model = Reliable(p, initialize(p, "median"), a["risk"])
    b = p.count + 8
    assert model.greedy(b) == model.greedy(b, lazy=False)
    A, r, x = model.polytope(b)
    assert max(A @ x - r) < 1e-10
    f, g = model.continuous(x, b)
    for i in (0, model.k, model.k + p.count):
        delta = np.zeros_like(x)
        delta[i] = 1e-5
        deriv = (model.continuous(x + delta, b)[0] - model.continuous(x - delta, b)[0]) / 2e-5
        assert abs(deriv - g[i]) < 1e-6
    ids = model.greedy(b)
    z = np.isin(np.arange(model.k), ids).astype(float)
    w = np.zeros_like(z)
    for group in model.groups:
        idx = group[z[group] > 0]
        w[idx[np.argmax(model.w[idx])]] = 1
    c = np.bincount(p.cone, w * model.w)
    explicit = model.continuous(np.r_[z, np.sqrt(model.deficit(c)), w], b)[0]
    assert np.isclose(model.score(ids), explicit)
    model.penalty = 1e5
    seed = list(model.greedy(p.count))
    j = next(i for i in range(model.k) if i not in seed and model.a[i] > 0)
    assert model.score(seed + [j]) < model.score(seed) + model.penalty * model.a[seed].sum() * (
        1 / len(seed) - 1 / (len(seed) + 1)
    )


def test_equal_risk_spread_and_start():
    d = simulate(variants[0], modes[1], 101)[0]
    m = Reliable(d, initialize(d, "median"), np.zeros(len(d.obs)))
    b = m.k // 2
    for size in (d.count, b, m.k):
        ids = m.consistency(size, spread=True)
        assert len(set(ids)) == size and len(set(d.cone[list(ids)])) == d.count
    assert np.median(d.pose[list(m.consistency(b, spread=True))]) > d.pose.max() * 0.4
    m.a[:] = risk(d)["risk"]
    assert set(np.flatnonzero(d.pose == 0)) <= set(m.greedy(d.count, protect_start=True))
    np.testing.assert_array_equal(
        np.sort(m.a[list(m.consistency(b))]), np.sort(m.a[list(m.consistency(b, spread=True))])
    )
