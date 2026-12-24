import os
from pathlib import Path

import numpy as np
import pytest

from fsae_graphslam.core import initialize, unpack
from fsae_graphslam.observations import prefix
from fsae_graphslam.trust import MODELS
from fsae_graphslam.trust_data import sample
from fsae_graphslam.trust_warm import MODES, History, seed_state
from fsae_graphslam.warm_schedule import dispatch


def test_modes():
    s = sample("E4-A-L", "burst", 18023)
    a, b = prefix(s.view, 6), prefix(s.view, 21)
    x = initialize(a.data, "median")
    x[-2 * a.data.count :] += 0.4
    x[12] += 0.1
    prev = History.success(a.data, a.landmarks, x)
    d = b.data
    ids = b.landmarks
    cold = initialize(d, "median")
    for mode in MODES:
        np.testing.assert_array_equal(seed_state(d, ids, mode), cold)
        p, m = unpack(d, seed_state(d, ids, mode, prev))
        pc, mc = unpack(d, cold)
        np.testing.assert_array_equal(p[:6], prev.poses if mode in ("W1", "W3") else pc[:6])
        if mode in ("W1", "W3"):
            np.testing.assert_allclose(p[6:, 0], pc[6:, 0] + 0.1)
        if mode in ("W2", "W3"):
            for k, v in prev.landmarks.items():
                np.testing.assert_array_equal(m[ids == k][0], v)
        if mode == "W0":
            np.testing.assert_array_equal(m, mc)
    with pytest.raises(ValueError):
        seed_state(a.data, a.landmarks, "W3", prev)


def test_skip_failure(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import p1_warm as w

    s = sample("E4-A-L", "burst", 18023)

    def fake(d, x, *args, **kw):
        return x, dict(
            reason="step" if len(d.odom) == 10 else "limit", iterations=0, rejected=0, detail=None
        )

    monkeypatch.setattr(w, "optimize_trust", fake)
    rows, _ = w.sequence(s, "M5", "GN", "W3", {}, timing=True, stop=20)
    assert [r["source"] for r in rows] == [None, None, 10, 10]


def probe(model):
    import p1_warm as w

    s = sample("E4-A-L", "burst", 18023)
    ref = w.cold(s, w.BASE / "V1/E4-A-L__burst__18023", model, "GN")
    a, _ = w.sequence(s, model, "GN", "W0", ref, stop=10)
    b, _ = w.sequence(s, model, "GN", "W3", ref, stop=10)
    assert a[0]["final"] == b[0]["final"]
    return os.sched_getaffinity(0), a, b


@pytest.mark.skipif(
    not set(range(1, 8)) <= os.sched_getaffinity(0), reason="needs physical cores 1-7"
)
def test_pinned_parallel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    result = dispatch(probe)
    for cpu, (m, (cpus, a, b)) in enumerate(zip(MODELS, result, strict=True), 1):
        assert cpus == {cpu}
        assert probe(m)[1:] == (a, b)
