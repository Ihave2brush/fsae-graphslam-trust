import numpy as np
import pytest

from fsae_graphslam.core import huber_terms, initialize, optimize
from fsae_graphslam.observations import disturbances, generate, nominal, prefix
from fsae_graphslam.simulation import modes, simulate, variants


def test_replay_and_isolation():
    d, _ = simulate(variants[0], modes[1], 11)
    assert generate(d, modes[1], covariance="legacy_true")[0].data is d
    v, _ = generate(d, modes[1])
    assert np.array_equal(v.data.obs, d.obs) and not np.array_equal(v.data.R, d.R)
    d.R[:] = np.nan
    args = dict(drop=0.3, pulse=0.1, outlier=0.1)
    v, a = generate(d, modes[1], **args)
    w, b = generate(d, modes[1], **args)
    assert np.array_equal(v.data.obs, w.data.obs)
    assert np.allclose(v.data.obs, (d.obs + a["offset"] + a["shift"][d.pose])[a["keep"]])
    assert np.allclose(v.data.R, nominal(v.data.obs, modes[1]))
    assert np.allclose(np.linalg.norm(a["offset"], axis=1), 0.5 * a["bad"])
    assert np.array_equal(a["bad"], generate(d, modes[1], outlier=0.1)[1]["bad"])
    assert generate(d, modes[1], drop=1)[0] is None
    assert prefix(v, 1) is None
    p = prefix(v, 20)
    assert np.array_equal(p.landmarks[p.data.cone], d.cone[p.rows])
    assert np.all(d.pose[p.rows] < 20)
    assert np.array_equal(a["keep"], b["keep"])


def test_ar():
    _, a = disturbances(12000, 11, ar=0.25, phi=0.85)
    assert abs(a.std() - 0.25) < 0.02
    assert abs(np.corrcoef(a[:-1, 0], a[1:, 0])[0, 1] - 0.85) < 0.03


def test_huber():
    cost, w = huber_terms(np.array([2.0, 0.0, 0.0, 3.0, 4.0]), 1, 2.0)
    assert cost == 10 and np.allclose(w, [1, 0.4])
    d, _ = simulate(variants[0], modes[1], 11)
    d.obs[0, 0] += 3
    assert np.linalg.norm(initialize(d) - initialize(d, "median")) > 1
    for init in ("first", "median"):
        x = initialize(d, init)
        base = optimize(d, x)[0]
        assert np.allclose(base, optimize(d, x, huber=1e8)[0])
        y, info = optimize(d, x, huber=2.0)
        assert info["reason"] in ("gradient", "step")
        assert np.all(np.isfinite(y))
    with pytest.raises(ValueError):
        optimize(d, x, huber=0)
