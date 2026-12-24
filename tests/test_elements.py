from pathlib import Path

import numpy as np
import pytest
import yaml

from fsae_graphslam.core import initialize, linearize
from fsae_graphslam.elements import elements, layout, observe, simple

cfg = yaml.safe_load(Path("configs/sweep.yaml").read_text())


def test_crossing():
    assert not simple(np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]]))


@pytest.mark.parametrize("spec", elements, ids=[s["case"] for s in elements])
def test_element(spec):
    left = layout(spec, 1, cfg)
    right = layout(spec, -1, cfg)
    np.testing.assert_allclose(left[0][:, :2] * [1, -1], right[0][:, :2], atol=1e-10)
    np.testing.assert_allclose(
        np.array(left[1]["cones"]).reshape(-1, 2, 2)[:, ::-1] * [1, -1],
        np.array(right[1]["cones"]).reshape(-1, 2, 2),
        atol=1e-10,
    )
    for geometry in (left, right):
        d, truth, m = observe(geometry, 11, False)
        assert abs(linearize(d, initialize(d))[0]).max() < 1e-8
        assert m["clearance"] >= spec["clear_width_m"] / 2 - 1e-9
        assert min(np.ravel(m["spacing"])) > 0
        assert np.allclose(np.diff(d.time_s), 1 / 30)
        assert np.allclose(d.Q[:, 0, 0], 0.025**2 * np.diff(m["s"]))
        assert np.allclose(d.Q[:, 2, 2], 0.012**2 * np.diff(m["time"]))
        assert np.max(np.square(m["speed"]) * np.abs(m["curvature"])) <= 14.715001
        assert min(m["speed"]) > 0
        assert all(d.count <= b <= len(d.obs) for b in cfg["e4_budgets"])
        if "turn_angle_deg" in spec:
            assert np.isclose(abs(np.rad2deg(m["angle"])), spec["turn_angle_deg"])
        else:
            assert abs(m["angle"]) < 1e-9
        assert np.array_equal(observe(geometry, 47)[0].obs, observe(geometry, 47)[0].obs)
