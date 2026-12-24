import numpy as np
import pytest

from fsae_graphslam.core import initialize
from fsae_graphslam.observations import generate, nominal, prefix
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes, simulate, variants


def test_prefix_independent_of_future_and_truth():
    raw, _ = simulate(variants[3], modes[1], 101)
    args = dict(drop=0.3, ar=0.18)
    v, _ = generate(raw, modes[1], **args)
    p = prefix(v, 15)
    raw.obs[raw.pose >= 15] += 10
    q = prefix(generate(raw, modes[1], **args)[0], 15)
    assert np.array_equal(p.rows, q.rows)
    for d in (p.data, q.data):
        assert np.allclose(d.R, nominal(d.obs, modes[1]))
        assert d.pose.max() < 15 and len(d.odom) == 14
    assert np.array_equal(initialize(p.data, "median"), initialize(q.data, "median"))
    assert np.array_equal(risk(p.data)["risk"], risk(q.data)["risk"])
    with pytest.raises(ValueError):
        generate(raw, modes[1], covariance="legacy_true", **args)


def test_early_budget_and_history():
    raw, _ = simulate(variants[3], modes[1], 101)
    v, _ = generate(raw, modes[1])
    d = prefix(v, 3).data
    a = risk(d)
    assert np.isnan(a["individual"]).all()
    assert np.all(a["risk"] == 0.5)
    model = Reliable(d, initialize(d, "median"), a["risk"])
    with pytest.raises(ValueError):
        model.greedy(d.count - 1)
    assert len(model.greedy(d.count)) == d.count
