import numpy as np
import pytest

from fsae_graphslam.observations import generate, prefix
from fsae_graphslam.simulation import modes, simulate, variants
from fsae_graphslam.swaps import exchange


@pytest.fixture
def view():
    raw, t = simulate(variants[0], modes[1], 501)
    v, _ = generate(raw, modes[1], drop=0.1)
    return v, t[1][v.landmarks]


def test_swap(view):
    v, p = view
    d = v.data

    def swap(rate):
        return exchange(d, v.landmarks, p, rate, "adjacent_same_side", 10, 3)

    assert np.array_equal(swap(0)[0].cone, d.cone)
    new, events, _ = swap(0.1)
    assert events == swap(0.1)[1] and 0 < len(events) <= int(0.1 * len(d.obs) / 2)
    assert len(events) * 2 == sum(new.cone != d.cone)
    for _, f, a, b, j, h, size, _ in events:
        assert d.pose[a] == d.pose[b] == f and size <= 3
        assert min(np.linalg.norm(d.obs[[a, b]], axis=1)) >= 10
        assert (new.cone[a], new.cone[b]) == (h, j)
    assert np.array_equal(new.obs, d.obs) and np.array_equal(new.R, d.R)
    assert not hasattr(new, "swapped")
    assert prefix(v, 5) is not None


def test_gate(view):
    from fsae_graphslam.gate import gate
    from fsae_graphslam.reliable import risk

    v, _ = view
    opts = dict(window=4, tau=4.5, refs=3, alpha=100, protect=True)
    g, keep, s, flag = gate(v.data, "soft", **opts)
    np.testing.assert_allclose(s, risk(v.data)["median"], equal_nan=True)
    np.testing.assert_allclose(g.R[flag], 100 * v.data.R[flag])
    cut = prefix(v, 20).data
    for mode in ("hard", "soft"):
        sub = gate(cut, mode, **opts)
        np.testing.assert_allclose(
            sub[2], gate(v.data, mode, **opts)[2][: len(cut.obs)], equal_nan=True
        )


def test_budget_and_ranges(view):
    from fsae_graphslam.lookahead import budget, reliable_range, stratified

    assert budget(100, 95, 5, 95) == (95, 95, "strict")
    assert budget(100, 94, 5, 95) == (95, 94, "gate_capped")
    assert budget(100, 94, 5, 95, False)[1] is None
    assert budget(100, 94, 15, 10)[1] is None
    d = view[0].data
    for b in [d.count, len(d.obs) // 2, len(d.obs)]:
        ids, _ = stratified(d, b, 12, 3, 1)
        assert len(ids) == b and len(set(d.cone[ids])) == d.count
    series = [(18, 0.2), None, (14, 0.2), (12, 0.1), (10, np.inf)]
    result = reliable_range(series, 0.3, 2)
    assert result["start"] == 14 and result["confirmed_m"] == 12 and result["relapse"]
    assert reliable_range(series, 0.1, 2)["start"] == 0


def test_far_design(view):
    from fsae_graphslam.core import initialize
    from fsae_graphslam.far_design import FarDesign

    d = prefix(view[0], 9).data
    m = FarDesign(d, initialize(d, "median"))
    b = len(d.obs) // 2
    A, r, x = m.polytope(b)
    assert x.size == m.k + d.count and np.max(A @ x - r) < 1e-10
    _, grad = m.continuous(x, b)
    for i in (1, m.k):
        h = np.zeros_like(x)
        h[i] = 1e-5
        assert np.isclose(
            (m.continuous(x + h, b)[0] - m.continuous(x - h, b)[0]) / 2e-5, grad[i], atol=1e-7
        )
    a, c = [], []
    ids = m.greedy(b, trace=a)
    m.greedy(b, lazy=False, trace=c)
    np.testing.assert_allclose(a, c, atol=1e-10)
    z = np.zeros(m.k)
    z[ids] = 1
    u = np.maximum(0, 1 - np.bincount(d.cone, z * m.far) / m.q)
    assert np.isclose(m.score(ids), m.continuous(np.r_[z, u], b)[0])


def test_history_recovery(view):
    from fsae_graphslam.gate import gate

    d = view[0].data
    ids = next(
        np.flatnonzero(d.cone == j)[:8]
        for j in range(d.count)
        if np.count_nonzero(d.cone == j) >= 8 and np.all(np.diff(d.pose[d.cone == j][:8]) == 1)
    )
    pairs = [[] for _ in d.pose]
    for n, k in enumerate(ids):
        pairs[k] = [(j, 10.0 if n >= 3 and m < 3 else 0.0) for m, j in enumerate(ids[:n])]
    opts = dict(window=4, tau=4.5, refs=3, alpha=10, protect=True, pairs=pairs)
    assert gate(d, "hard", **opts)[3][ids[3:]].all()
    assert (
        gate(d, "hard", reset=3, **opts)[3][ids].tolist() == [False] * 3 + [True] * 3 + [False] * 2
    )
    assert not gate(d, "soft", **opts)[3][ids[-1]]
