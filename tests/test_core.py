import numpy as np
import pytest
import yaml
from scipy.optimize import least_squares

from fsae_graphslam.core import initialize, linearize, optimize, unpack, wrap
from fsae_graphslam.types import Dataset

cfg = yaml.safe_load(open("configs/verification.yaml"))


def fixture():
    # (0,0,0), (1,0,pi/2), (1,1,pi); cones (2,1),(3,-1).
    d = Dataset(
        "T0-3p2c",
        np.arange(3),
        [[1, 0, np.pi / 2]] * 2,
        np.tile(np.diag([0.1, 0.2, 0.3]), (2, 1, 1)),
        np.repeat(np.arange(3), 2),
        np.tile([0, 1], 3),
        [[2, 1], [3, -1], [1, -1], [-1, -2], [-1, 0], [-2, 2]],
        np.tile([[0.1, 0.02], [0.02, 0.2]], (6, 1, 1)),
        2,
    )
    return d, np.array([1, 0, np.pi / 2, 1, 1, -np.pi, 2, 1, 3, -1])


def test_derivatives():
    d, x = fixture()
    np.testing.assert_allclose(initialize(d), x, atol=1e-14)
    assert np.linalg.norm(linearize(d, x)[0]) < 1e-13
    for ids, free, rank in [
        (None, False, 10),
        (None, True, 10),
        ([0, 2, 4], False, 8),
        ([], False, 6),
    ]:
        J = linearize(d, np.r_[0, 0, 0, x] if free else x, ids, free)[1].toarray()
        print(J.shape, np.linalg.matrix_rank(J))
        assert np.linalg.matrix_rank(J) == rank
    with pytest.raises(ValueError, match="rank"):
        optimize(d, x, ids=[0, 2, 4])
    x[2] = -np.pi + 1e-8
    x[5] = np.pi - 1e-8
    assert abs(wrap(x[5] - x[2]) + 2e-8) < 1e-14
    for h in cfg["steps"]:
        num = np.array(
            [
                (linearize(d, x + v)[0] - linearize(d, x - v)[0]) / (2 * h)
                for v in h * np.eye(len(x))
            ]
        ).T
        exact = linearize(d, x)[1].toarray()
        print(h, np.max(abs(num - exact)))
        np.testing.assert_allclose(num, exact, atol=cfg["atol"], rtol=cfg["rtol"])


@pytest.mark.parametrize("method", ["GN", "LM"])
@pytest.mark.parametrize("pose", [True, False])
def test_recovery(method, pose):
    d, x = fixture()
    initial = x.copy()
    if pose:
        initial[:3] += cfg["pose_offset"]
    else:
        initial[-2:] += cfg["landmark_offset"]

    def reference(y):
        p, m = unpack(d, y)

        def body(a, v):
            return np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) @ v

        rows = []
        for i, u in enumerate(d.odom):
            diff = p[i + 1] - p[i]
            rows.extend(d.Wo[i] @ np.r_[u[:2] - body(p[i, 2], diff[:2]), wrap(u[2] - diff[2])])
        for k, i in enumerate(d.pose):
            rows.extend(d.Wm[k] @ (d.obs[k] - body(p[i, 2], m[d.cone[k]] - p[i, :2])))
        return np.array(rows)

    ref = least_squares(reference, initial)
    assert ref.success
    y, info = optimize(d, initial, method)
    print(method, pose, info)
    assert info["reason"] in ("gradient", "step")
    for target in [x, ref.x]:
        e = y - target
        e[[2, 5]] = wrap(e[[2, 5]])
        assert abs(e).max() < cfg["recovery"]
