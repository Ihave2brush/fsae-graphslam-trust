"""Regression tests for the expanded validation protocol."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def research(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import timeline

    return timeline


def test_station_labels_and_future_isolation(research):
    from dev_pilot import ahead

    from fsae_graphslam.core import initialize
    from fsae_graphslam.observations import generate, prefix
    from fsae_graphslam.reliable import risk
    from fsae_graphslam.simulation import modes

    for i in range(3):
        raw, truth, meta = research.scene(i, 101)
        geo = research.geometry(raw, truth, meta, i)
        assert len(geo[1]) == raw.count
        v, _ = generate(raw, modes[1], drop=0.3)
        scores = risk(v.data)["risk"]
        for f in (5, 65, len(raw.time_s) - 1):
            u = prefix(v, f + 1)
            assert np.allclose(risk(u.data)["risk"], scores[: len(u.rows)])
            y = initialize(u.data, "median")
            result = research.evaluate(raw, truth, geo, u, f, y)
            if i == 1:
                old = ahead(raw, truth, u, y, f)
                np.testing.assert_allclose(result["look"], old["look"])
            assert len(result["bins"].split()) == 8


def test_holdout_geometry(research):
    from holdout import track

    ticks, poses, cones, s = track()
    np.testing.assert_allclose(poses[0], np.zeros(3))
    np.testing.assert_allclose(poses[-1], [6, 0, 0], atol=1e-8)
    assert s[0] == -6 and s[-1] == 240
    assert np.all(np.diff(ticks) > 0)
    assert np.max(np.diff(s) / np.diff(ticks)) <= 12 + 1e-8
    assert cones.shape == (138, 2)
    np.testing.assert_allclose(np.linalg.norm(cones[0] - cones[1]), 3.785)
