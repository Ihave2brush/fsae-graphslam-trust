import numpy as np
import pytest

from fsae_graphslam.core import initialize, linearize
from fsae_graphslam.selection import Design, scores, winner
from fsae_graphslam.types import Dataset


def test_known():
    a = np.sqrt(3)
    d = Dataset(
        "T0-2p2c",
        [0, 1],
        [[1, 0, 0]],
        [np.eye(3)],
        np.array([0, 0, 1, 1]),
        np.array([0, 1, 0, 1]),
        [[2, 0], [1 + a, 1], [1, 0], [a, 1]],
        np.tile(np.eye(2), (4, 1, 1)),
        2,
    )
    x = initialize(d)
    design = Design(d, x)
    table = design.exact(2) | design.exact(3)
    assert np.allclose(sorted(np.exp(v[0]) for v in table.values()), [1] * 4 + [12] * 2 + [21] * 2)
    assert winner(table) == (0, 1, 3)
    assert design.greedy(3) == winner(table)
    J = linearize(d, x)[1]
    assert np.allclose(scores((J.T @ J).toarray()), design.exact(4)[(0, 1, 2, 3)])
    for b in [1, 5]:
        with pytest.raises(ValueError):
            design.exact(b)
    for ids in [(0, 2), (0, 1, 1)]:
        with pytest.raises(ValueError):
            design.matrix(ids)
    pytest.importorskip("cvxpy")
    for method in ["SQP", "Clarabel"]:
        ids, info = design.relax(3, method)
        assert len(ids) == 3 and info["upper"] >= np.log(21) - 1e-7
        assert info["violation"] < 1e-6 and abs(info["kkt_gap"]) < 0.001
