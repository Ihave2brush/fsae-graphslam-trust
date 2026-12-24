import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from verify_replay import load, verify  # noqa: E402


def test_replay_checkpoints():
    data = load()
    verify(data)
    frames = data["frames"]
    assert sum(len(f["obs"]) for f in frames) == 1178
    assert sum(f["rows"][1]["reason"] == "limit" for f in frames[1:]) == 5
    for i, frame in enumerate(frames[1:], 1):
        assert frame["time"] == pytest.approx(i / 30)
        assert len({r["initial"] for r in frame["rows"]}) == 1
        for row in frame["rows"]:
            if row["reason"] == "limit":
                assert "map" not in row and "poses" not in row
                continue
            error = np.array(row["cones"]) - np.array(data["cones"])[frame["ids"]]
            assert np.sqrt(np.mean(np.sum(error**2, axis=1))) == pytest.approx(row["map"], abs=1e-7)
    frames[70]["rows"][0]["map"] = 0
    with pytest.raises(ValueError):
        verify(data)


def test_replay_weights(monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    from trust_final import CAL, run

    from fsae_graphslam.core import linearize

    sample = run.sample("T1-S0", "burst", 18097)
    d = run.prefix(sample.view, 71).data
    x, _ = run.fit(d, "M5", "GN", CAL)
    r = linearize(d, x)[0][3 * len(d.odom) :].reshape(-1, 2)
    distance = np.maximum(1.5, np.linalg.norm(d.obs, axis=1))
    phi = 16 * (0.25 + 0.75 / (1 + np.exp(1.5 * (distance - 15))))
    expected = (phi / (phi + np.sum(r**2, axis=1))) ** 2
    row = load()["frames"][70]["rows"][2]
    np.testing.assert_allclose(row["weights"], expected[d.pose == 70], atol=1e-9)


@pytest.mark.parametrize("case", ["burst", "isolated", "clean", "drift", "circuit"])
def test_replay_inspector(case):
    data = load(case)
    verify(data)
    for frame in data["frames"][1:]:
        for original, assigned, distance in frame["obs"]:
            assert original in frame["ids"] and assigned in frame["ids"]
            assert distance >= 0
        row = frame["rows"][2]
        if "poses" not in row:
            continue
        d = np.array([obs[2] for obs in frame["obs"]])
        phi = 16 * (0.25 + 0.75 / (1 + np.exp(1.5 * (np.maximum(d, 1.5) - 15))))
        expected = (phi / (phi + np.square(row["residuals"]))) ** 2
        np.testing.assert_allclose(row["weights"], expected, atol=5e-9)
        diff = np.array(row["cones"]) - np.array(data["cones"])[frame["ids"]]
        assert np.sqrt(np.mean(np.sum(diff**2, axis=1))) == pytest.approx(row["map"], abs=1e-7)


def test_autocross_replays_share_route_and_solved_samples():
    reference = load("isolated")
    for case in ("isolated", "clean", "drift"):
        data = load(case)
        assert data["graph"] == ["T3-Autocross-Holdout-2027", case, 18011]
        assert data["truth"] == reference["truth"]
        assert data["cones"] == reference["cones"]
        assert len(data["frames"]) == 125
        for frame, ref in zip(data["frames"], reference["frames"], strict=True):
            assert (frame["frame"], frame["time"]) == (ref["frame"], ref["time"])
            assert all(r["reason"] == "step" for r in frame["rows"])
