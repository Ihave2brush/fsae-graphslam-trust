from pathlib import Path

import numpy as np
import pytest

from fsae_graphslam.core import initialize, linearize
from fsae_graphslam.trust import Loss, optimize_trust


@pytest.fixture
def check(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import p1_trust_step0

    return p1_trust_step0


def test_step0(check):
    check.main()


def test_scales_and_limits(check):
    obs = np.array([[0.0, 0.0], [1.5, 0.0], [10.0, 0.0], [20.0, 0.0], [30.0, 0.0]])
    params = check.PARAMS
    linear = Loss.prepare(obs, "M4b", **params)
    np.testing.assert_allclose(linear.scale[[0, 1, 3, 4]], [16, 16, 4, 4])
    dist = Loss.prepare(obs, "M5", **params)
    assert dist.scale[0] == dist.scale[1] and dist.scale[2] == 10
    assert np.all(np.diff(dist.scale[1:]) < 0)
    for key, value in [("epsilon", 0), ("gamma", 0), ("phi0", np.inf), ("r0", 20)]:
        with pytest.raises(ValueError):
            Loss.prepare(obs, "M5", **(params | {key: value}))
    r = np.r_[2.0, 0.0, 0.0, np.tile([2.0, 0.0], 5)]
    cost, w = dist.terms(r, 3)
    np.testing.assert_allclose(w, (dist.scale / (dist.scale + 4)) ** 2)
    assert cost == pytest.approx(2 + 2 * np.sqrt(w).sum())


def test_rejection_and_failure(check, monkeypatch):
    d = check.fixture("wrong")
    x0 = initialize(d, "median") + np.linspace(-5, 5, 13)
    loss = Loss.prepare(d.obs, "M5", **check.PARAMS)

    def run(limit):
        return optimize_trust(d, x0, "M5", check.PARAMS, max_iter=limit)

    _, info = run(240)
    for i, row in enumerate(info["history"][:-1]):
        nxt = info["history"][i + 1]
        assert len(row["landmark_min"]) == d.count
        if row["accepted"]:
            assert nxt["cost"] == row["trial"] < row["cost"]
        else:
            before, _ = run(i)
            after, limited = run(i + 1)
            assert limited["reason"] == "limit"
            np.testing.assert_array_equal(before, after)
            assert nxt["damping"] > row["damping"]
            assert row["trial"] >= loss.terms(linearize(d, before)[0], 9)[0]
    assert info["rejected"] > 0

    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError

    monkeypatch.setattr("fsae_graphslam.trust.solve", fail)
    assert run(1)[1]["reason"] == "singular"


def test_complete_events(check):
    from p1_trust_data import audit

    for scenario in ("isolated", "burst", "nearest", "mixed"):
        row = audit(0, scenario)
        assert 0 < row["actual"] <= row["target"]
        if scenario == "burst":
            assert row["dimension"] >= 100 and row["reason"] in ("gradient", "step")


def test_huber_distance(check):
    obs = np.array([[1.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    r = np.r_[2.0, 0.0, 0.0, np.tile([1.75, 0.0], 3)]
    loss = Loss.prepare(obs, "M2b", **check.PARAMS)
    cost, w = loss.terms(r, 3)
    delta = 2 * np.sqrt(loss.scale)
    assert w[0] == 1 > w[1] > w[2]
    assert cost == pytest.approx(2 + 1.75**2 / 2 + sum(delta[1:] * (1.75 - delta[1:] / 2)))
    const = Loss.prepare(obs, "M2b", **(check.PARAMS | {"epsilon": 1}))
    assert np.all(const.terms(r, 3)[1] == 1)


def test_pilot(check):
    from p1_trust_pilot import SCENARIOS, SWAPS, sample

    clean = sample(0, "clean", 501)[0]
    for scenario in SCENARIOS:
        d, _, a = sample(0, scenario, 501)
        assert a == sample(0, scenario, 501)[2]
        np.testing.assert_allclose(d.R, check.nominal(d.obs, check.modes[1]))
        if scenario in SWAPS:
            rate, minimum, length = SWAPS[scenario]
            n = np.count_nonzero(np.linalg.norm(d.obs, axis=1) >= minimum)
            assert n == a["eligible"]
            assert a["changed"] == int(n * rate / (2 * length)) * 2 * length
            assert all(
                min(np.linalg.norm(d.obs[[e[2], e[3]]], axis=1)) >= minimum for e in a["events"]
            )
        if scenario == "far_outlier":
            diff = d.obs - clean.obs
            assert np.all(diff[:, 1] == 0)
            assert np.count_nonzero(diff) == a["eligible"] // 10
            assert all(0.6 <= abs(v) <= 0.8 for v in a["offset"])
            assert min(a["pre_range"]) >= 10
