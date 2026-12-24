import numpy as np

from fsae_graphslam.core import initialize, linearize, unpack, wrap
from fsae_graphslam.simulation import center, modes, simulate, variants


def test_tracks():
    for v in variants:
        d, (p, m) = simulate(v, modes[1], 11, False)
        assert len(p) == 151 and d.time_s[-1] == 5
        assert np.allclose(wrap(p[-1, 2] - 35 * v["curvature_inv_m"]), 0)
        assert np.allclose(unpack(d, initialize(d))[1], m)
        assert abs(linearize(d, initialize(d))[0]).max() < 1e-9
        ranges = np.linalg.norm(d.obs, axis=1)
        assert ranges.min() >= 1.5 and ranges.max() <= 20
        assert np.max(abs(np.arctan2(d.obs[:, 1], d.obs[:, 0]))) <= np.deg2rad(36.7)
        assert np.allclose(d.R[:, 0, 0], (0.012 + 0.0005 * ranges**2) ** 2)
        assert np.allclose(
            d.Q[0].diagonal(), np.array([0.025, 0.012, 0.012]) ** 2 * [1 / 3, 1 / 3, 1 / 30]
        )
        for side in [1.864, -1.864]:
            assert np.any(np.all(np.isclose(m, [v.get("cone_spacing_m", 3.5), side]), axis=1))
    assert np.allclose(center(np.array([15, 15 + np.pi]), 0.5, 15)[1], [17, 2, np.pi / 2])


def test_replay():
    for mode in modes:
        d, _ = simulate(variants[1], mode, 47)
        replay, _ = simulate(variants[1], mode, 47)
        for field in vars(d):
            np.testing.assert_array_equal(getattr(d, field), getattr(replay, field))
        assert not hasattr(d, "truth")


def test_e3_pairing_and_common_budgets():
    from pathlib import Path

    import yaml

    config = yaml.safe_load(Path("configs/sweep.yaml").read_text())
    for variant in variants:
        a, truth = simulate(variant, modes[0], 23)
        b, other = simulate(variant, modes[1], 23)
        clean, _ = simulate(variant, modes[0], 23, False)
        for p, q in zip(truth, other, strict=True):
            np.testing.assert_array_equal(p, q)
        for attr in ("pose", "cone", "odom", "Q", "time_s"):
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
        assert all(a.count <= budget <= len(a.obs) for budget in config["e3_budgets"])
        # Paired standardized draws isolate the two covariance models.
        np.testing.assert_allclose(
            (a.obs - clean.obs) / np.sqrt(a.R.diagonal(axis1=1, axis2=2)),
            (b.obs - clean.obs) / np.sqrt(b.R.diagonal(axis1=1, axis2=2)),
            atol=1e-11,
        )
