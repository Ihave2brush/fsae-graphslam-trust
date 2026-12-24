"""Regression checks for paired benchmark summaries and the burst replay."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from build_benchmark import build, paired, tables  # noqa: E402


def test_report_cohorts():
    build(check=True)
    data = tables()
    scenes = {r["scene"]: r for r in data["scenario_comparison"]}
    assert len(scenes) == 8 and sum(r["n"] for r in scenes.values()) == 970
    assert scenes["burst"]["n"] == 123
    assert scenes["burst"]["reduction_pct"] == pytest.approx(40.48681450)
    assert scenes["drift"]["reduction_pct"] < 0
    assert [(r["converged"], r["common"]) for r in data["convergence"]] == [
        (1000, 970),
        (997, 970),
        (973, 970),
        (771, 386),
        (638, 386),
        (626, 386),
    ]
    assert [r["common"] for r in data["solver_comparison"]] == [13, 13, 13]
    assert [round(r["median_ms"], 2) for r in data["solver_comparison"]] == [10.09, 20.47, 185.52]
    _, huber, proposed = data["full_circuit"]
    assert proposed["common"] == 34 and proposed["total"] == 40
    assert proposed["common_map_cm"] < huber["common_map_cm"]
    assert proposed["all_map_cm"] > huber["all_map_cm"]


def test_reject_duplicate_or_missing_pair():
    row = dict(track="track", scene="burst", seed="1", model="M1")
    with pytest.raises(ValueError, match="Duplicate"):
        paired([row, row], ("M1", "M2"), 1)
    with pytest.raises(ValueError, match="complete groups"):
        paired([row], ("M1", "M2"), 1)


def test_replay_burst(monkeypatch):
    """T1-S0, seed 18097. Score only after fitting the measurement graph."""
    from functools import partial

    monkeypatch.syspath_prepend("scripts")
    from trust_final import batch, run

    sample = run.sample("T1-S0", "burst", 18097)
    expected = {"M1": 117.57802975, "M2": 10.10414799, "M5-CAL": 4.26924958}
    for label, model, method, params in batch("holdout")[1]:
        if label in expected:
            fit = partial(run.fit, model=model, method=method, p=params)
            row = run.evaluate(sample, fit, timeline=False)["full"]
            assert row["reason"] == "step"
            assert 100 * row["map"] == pytest.approx(expected.pop(label), abs=1e-6)
    assert not expected
