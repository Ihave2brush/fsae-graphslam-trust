import numpy as np
from scipy.spatial import cKDTree

from fsae_graphslam.core import initialize, unpack
from fsae_graphslam.frozen_map import Stream, localize, match, system
from fsae_graphslam.trackdrive import NAME, course, lap
from fsae_graphslam.trust_plan import PLAN


def test_track_and_handoff():
    s, xy, yaw, world, clock, v = course()
    assert 480 < s[-1] <= 500 and s[-1] / clock[-1] > 3.5
    np.testing.assert_allclose(xy[-1], xy[0], atol=1e-7)
    assert len(world) == 280 and NAME.startswith("T4")
    first = lap("clean", 501, 1, False)
    poses, points = unpack(first.view.data, initialize(first.view.data))
    np.testing.assert_allclose(points, first.truth[1][first.view.landmarks], atol=1e-7)
    frozen = points.copy()
    anchor = poses[-1]
    for number in (2, 3):
        sample = lap("clean", 501, number, False)
        d = sample.view.data
        labels = np.where(sample.geometry.orange, 0, sample.geometry.side)
        colors = np.where(first.geometry.orange, 0, first.geometry.side)[first.view.landmarks]
        a = Stream(d.odom, d.Wo, d.pose, d.obs, d.Wm, labels[sample.raw.cone[sample.view.rows]])
        rows = localize(a, points, colors, anchor, "M5", PLAN["fixed"], {})
        np.testing.assert_allclose(
            [r[1:4] for r in rows], sample.truth[0][[r[0] for r in rows]], atol=1e-7
        )
        anchor = np.array(rows[-1][1:4])
        np.testing.assert_array_equal(points, frozen)
    assert lap("clean", 501, 2).audit["hash"] != lap("clean", 501, 3).audit["hash"]


def test_jacobian():
    rng = np.random.default_rng(11)
    p = rng.normal(size=(5, 3)) * 0.2
    args = (
        rng.normal(size=(4, 3)),
        np.tile(np.eye(3), (4, 1, 1)),
        np.array([1, 1, 2, 4]),
        rng.normal(size=(4, 2)),
        np.tile(np.eye(2), (4, 1, 1)),
        rng.normal(size=(4, 2)),
    )
    r, j = system(p, *args)
    for col in range(j.shape[1]):
        z = np.zeros_like(p)
        z.flat[col + 3] = 1e-6
        fd = (system(p + z, *args)[0] - system(p - z, *args)[0]) / 2e-6
        np.testing.assert_allclose(fd, j[:, col], atol=1e-8)


def test_color_gate_and_uniqueness():
    ids = match(
        cKDTree([[1.0, 0], [2.0, 0]]),
        np.array([1, -1]),
        np.zeros((1, 3)),
        np.zeros(4, int),
        np.array([[1.0, 0], [1.1, 0], [2.0, 0], [10.0, 0]]),
        np.array([1, 1, -1, 1]),
    )
    assert ids.tolist() == [0, -1, 1, -1]


def test_no_matches_uses_odometry_without_reset():
    a = Stream(
        np.tile([1.0, 0.0, 0.0], (6, 1)),
        np.tile(np.eye(3), (6, 1, 1)),
        np.array([], int),
        np.empty((0, 2)),
        np.empty((0, 2, 2)),
        np.array([], int),
    )
    rows = localize(
        a, np.array([[0.0, 0.0]]), np.array([1]), np.array([3.0, 5.0, 0.0]), "M1", PLAN["fixed"], {}
    )
    assert rows[-1][1:4] == (9.0, 5.0, 0.0)
    assert all(r[7] == "odometry" for r in rows)
