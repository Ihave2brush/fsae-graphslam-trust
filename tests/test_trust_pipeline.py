import pytest

from fsae_graphslam.trust_plan import PLAN, candidates, graphs, validate


def test_partition():
    dev = set(graphs("D"))
    val = {g for group in PLAN["groups"] for g in graphs(group)}
    assert len(dev) == 72 and len(val) == 1000 and dev.isdisjoint(val)
    with pytest.raises(ValueError):
        validate(PLAN | {"development": PLAN["validation"][:3]})
    with pytest.raises(ValueError):
        list(candidates("V1"))
    configs = list(candidates())
    assert len(configs) == 17
    for _, label, p in configs:
        assert sum(p[k] != v for k, v in PLAN["fixed"].items()) == int(label != "fixed")


def test_original_layouts():
    import numpy as np

    from fsae_graphslam.trust_geometry import scene

    for group, names in PLAN["groups"].items():
        if group.startswith("V6"):
            continue
        for name in names:
            d, t, g = scene(name, 0, noise=False)
            assert len(g.travel) == len(g.phase) == len(d.time_s)
            assert len(g.side) == len(g.original) == d.count
            assert np.all(np.diff(g.travel) > 0)
            assert np.allclose(t[0][0], 0)
            assert all(b - a == 2 for a, b in g.edges)
            if name == "T1-S0-6m":
                assert np.all(t[1][:, 0] % 6 == 0)
            if group == "V5":
                assert g.orange.sum() == 2
                np.testing.assert_allclose(t[1][g.orange], [[6, 1.8925], [6, -1.8925]])
                assert not any(a < 2 for a, b in g.edges)


def test_injection():
    import numpy as np

    from fsae_graphslam.observations import nominal
    from fsae_graphslam.simulation import modes
    from fsae_graphslam.trust_data import inject
    from fsae_graphslam.trust_geometry import scene

    raw, t, g = scene("T1-S0", 0, False)
    for case, params in PLAN["scenarios"].items():
        s = inject(raw, t, g, params)
        a = s.audit
        assert a == inject(raw, t, g, params).audit
        assert a["measurements"]["cone"] == s.view.data.cone.tolist()
        d = s.view.data
        np.testing.assert_allclose(d.R, nominal(d.obs, modes[1]))
        if "swap" in params:
            assert a["actual"] <= a["target"] and a["changed"] > 0
            assert all(row[6] == params["frames"] for row in a["events"])
            if case != "nearest":
                assert a["eligible"] == a["F"]
                assert all(
                    (
                        min(a["original"][j], a["original"][h]),
                        max(a["original"][j], a["original"][h]),
                    )
                    in g.edges
                    for _, _, _, _, j, h, _, _ in a["events"]
                )
    g.edges.clear()
    assert inject(raw, t, g, PLAN["scenarios"]["burst"]).audit["exposure"] == "none"
    assert inject(raw, t, g, dict(swap=0.3, frames=3, minimum=100)).audit["actual"] is None


def test_venues():
    import numpy as np
    from scipy.spatial import cKDTree

    from fsae_graphslam.trust_geometry import scene
    from fsae_graphslam.venues import venue

    for name in ("rule_accel_2027", "rule_skidpad_2027"):
        ticks, p, cones, s, phase, side, edges, orange = venue(name)
        assert np.all(np.diff(ticks) > 0) and np.allclose(p[0], 0)
        assert not cKDTree(cones).query_pairs(0.285 * np.sqrt(2))
        assert all(side[a] == side[b] and not (orange[a] or orange[b]) for a, b in edges)
        d, t, g = scene(name, 0, False)
        np.testing.assert_allclose(t[1], cones[g.original])
        assert len(np.unique(g.original)) == d.count
        if name == "rule_accel_2027":
            assert s[0] == -0.3 and s[-1] == pytest.approx(90)
            assert np.allclose(abs(cones[~orange, 1]), 5.128 / 2)
        else:
            assert s[0] == -15 and len(cones[~orange]) == 60
            assert list(dict.fromkeys(phase)) == ["entry", "R1", "R2", "L1", "L2", "exit"]
            for turn in ("R", "L"):
                first = set(d.cone[phase[d.pose] == turn + "1"])
                second = set(d.cone[phase[d.pose] == turn + "2"])
                assert len(first & second) >= 30
            for direction in (-1, 1):
                pts = cones[(np.sign(cones[:, 1]) == direction) & ~orange]
                radii = np.linalg.norm(pts - [15, direction * 9.125], axis=1)
                assert np.isclose(radii, 7.625 - 0.114).sum() == 17
                assert np.isclose(radii, 10.625 + 0.114).sum() == 13


def test_evaluator():
    import numpy as np

    from fsae_graphslam.core import initialize
    from fsae_graphslam.trust_data import inject
    from fsae_graphslam.trust_eval import distances, evaluate
    from fsae_graphslam.trust_geometry import scene

    hit = (8.0, 0.1)
    assert distances([hit, (7.0, np.inf), hit], PLAN["look"])["confirmed_m"] is None
    assert distances([hit, (7.0, 0.1), hit], PLAN["look"])["confirmed_m"] == 7
    s = inject(*scene("T1-S0", 0, False), {})

    def fit(d):
        assert max(d.pose) < len(d.time_s)
        assert not hasattr(d, "truth")
        if len(d.time_s) == 11:
            return None, dict(reason="limit")
        return initialize(d, "median"), dict(reason="step")

    out = evaluate(s, fit)
    assert out["scheduled"] == 31 and out["failed"] == 2 and out["numerical_failed"] == 1
    assert out["frames"][2]["groups"]["all"]["estimated"] == 0
    assert out["full"]["position"] < 1e-10
    s.view.data.obs[s.view.data.pose > 50] += 1
    assert evaluate(s, fit)["frames"][:11] == out["frames"][:11]
    loop = inject(*scene("T3-Autocross-Holdout-2027", 0, False), {})
    raw = loop.raw
    orange_frames = np.unique(raw.pose[loop.geometry.orange[raw.cone]])
    cut = orange_frames[np.flatnonzero(np.diff(orange_frames) > 1)[0] + 1]
    loop.geometry.travel[:] = 0
    assert evaluate(loop, fit)["before"]["frames"] == cut


def test_short_solvers():
    import numpy as np

    from fsae_graphslam.core import initialize
    from fsae_graphslam.observations import generate, prefix
    from fsae_graphslam.simulation import modes
    from fsae_graphslam.trust import optimize_sqp, optimize_trust
    from fsae_graphslam.trust_geometry import scene

    raw, _, _ = scene("T1-S0", 0, False)
    view, _ = generate(raw, modes[1])
    for n in PLAN["short_frames"]:
        d = prefix(view, n).data
        x = initialize(d, "median")
        y, info = optimize_sqp(d, x, "M5", PLAN["fixed"])
        assert info["reason"] == "success" and info["dimension"] == len(x) + len(d.obs)
        assert len(info["lower"]) == len(d.obs)
        np.testing.assert_allclose(y, x, atol=1e-8)
        _, limited = optimize_trust(d, x + 0.01, "M5", PLAN["fixed"], max_iter=1)
        assert limited["detail"] == "iteration_cap"
        assert limited["history"][0]["step_inf"] > 0


def test_schedule_and_freeze(tmp_path, monkeypatch):
    import json
    import sys
    from pathlib import Path
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import p1_trust_run as run

    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    calls = []

    def fake_sample(*graph):
        calls.append(graph)
        return SimpleNamespace(audit={"hash": "synthetic"}, view=SimpleNamespace(data=None))

    def fake_eval(sample, fit):
        return dict(
            full=dict(position=0.02, map=0.03, heading=0.001, reason="step"),
            success=0.9,
            confirmed_m=12,
            start=13,
            relapse=0,
            loss=0,
            failed=1,
            scheduled=30,
            numerical_failed=0,
            attempted=29,
        )

    monkeypatch.setattr(run, "sample", fake_sample)
    monkeypatch.setattr(run, "evaluate", fake_eval)
    monkeypatch.setattr(run, "timed", lambda *args: dict(median_ms=1))
    monkeypatch.setattr(run, "short_cases", lambda *args: [])
    monkeypatch.setattr(sys, "argv", ["p1_trust_run.py"])
    run.main()
    assert not calls
    root = tmp_path / "mock"
    with pytest.raises(ValueError):
        run.execute(root, "V1")
    assert not calls
    run.execute(root, "D1")
    run.execute(root, "D1")
    assert len(calls) == 72
    with pytest.raises(FileNotFoundError):
        run.execute(root, "V1")
    run.execute(root, "D2")
    assert len(json.loads((root / "D2/paired.json").read_text())) == 1080
    run.execute(root, "D3")
    assert all(d["label"] == "fixed" for d in run.choice(root)["decisions"].values())
    run.execute(root, "V6a")
    pairs = json.loads((root / "V6a/paired.json").read_text())
    assert len(pairs) == 40 * 28 and pairs[0]["file"] == pairs[1]["file"]
    assert pairs[0]["delta"]["start"] == pairs[0]["delta"]["confirmed_m"] == 0
    assert json.loads((root / "manifest.json").read_text())["distance_basis"] == "euclidean_truth_m"
    (root / "frozen.json").write_text("{}")
    with pytest.raises(ValueError, match="freeze"):
        run.execute(root, "V1")
    with pytest.raises(FileExistsError):
        run.save(root / "manifest.json", {})


def test_noiseless_serialization(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from p1_trust_run import encode, fit

    from fsae_graphslam.trust_data import inject
    from fsae_graphslam.trust_eval import evaluate
    from fsae_graphslam.trust_geometry import scene

    s = inject(*scene("T1-S0", 0, False), {})
    assert encode(evaluate(s, lambda d: fit(d, "M5", "LM", PLAN["fixed"]), timeline=False))


def test_selection():
    from fsae_graphslam.trust_schedule import select

    ok = dict(position=0.01, map=0.01, confirmed_m=12, success=0.9, failed=1)
    rows = {}
    for graph in graphs("D"):
        cell = {(m, label): ok.copy() for m, label, _ in candidates()}
        cell["M2", "fixed"] = ok
        if graph[1] == "burst":
            cell["M5", "gamma-0.5"]["position"] = 0.008
        if graph[1] == "clean":
            cell["M5", "phi0-25"]["failed"] = 2
            for (model, _), r in cell.items():
                if model == "M4":
                    r["confirmed_m"] = None
        rows[graph] = cell
    out = select(rows)
    assert out["decisions"]["M4"] is None
    assert out["chosen"]["M5"]["gamma"] == 0.5
    assert out["chosen"]["M5"]["phi0"] == 16


def test_euclidean_opportunities():
    import numpy as np

    from fsae_graphslam.trust_data import inject
    from fsae_graphslam.trust_eval import opportunity
    from fsae_graphslam.trust_geometry import scene

    s = inject(*scene("rule_skidpad_2027", 0, False), {"drop": 0.5})
    s.view.data.obs[:] = 100
    s.geometry.travel[:] = np.nan
    for f in (0, 100, 330):
        ids, distance = opportunity(s, f)
        mask = s.raw.pose == f
        np.testing.assert_array_equal(ids, s.raw.cone[mask])
        np.testing.assert_allclose(distance[ids], np.linalg.norm(s.raw.obs[mask], axis=1))
        assert len(ids) and max(distance[ids]) <= 20


def test_distance_bands_and_visits():
    from types import SimpleNamespace

    import numpy as np

    from fsae_graphslam.trust_eval import bands, visibility_visits

    r = np.array([1.5, 4.99, 5, 9.99, 10, 14.99, 15, 20])
    groups = bands(np.arange(len(r)), r)
    assert {k: v.tolist() for k, v in groups.items()} == {
        "1.5": [0, 1],
        "5": [2, 3],
        "10": [4, 5],
        "15": [6, 7],
    }
    raw = SimpleNamespace(time_s=np.arange(6), count=1, pose=[0, 1, 3, 4, 5], cone=[0] * 5)
    assert visibility_visits(raw)[[0, 5], 0].tolist() == [0, 1]


def test_confirmation_uses_true_radial_range():
    import numpy as np

    from fsae_graphslam.core import initialize
    from fsae_graphslam.trust_data import inject
    from fsae_graphslam.trust_eval import evaluate
    from fsae_graphslam.trust_geometry import scene

    s = inject(*scene("T1-S0", 0, False), {})
    out = evaluate(s, lambda d: (initialize(d, "median"), dict(reason="step")))
    assert out["distance_basis"] == "euclidean_truth_m"
    cone = next(c for c in out["cones"] if c["id"] == 8)
    for key, f in (("start", 5), ("confirmed_m", 10)):
        assert cone[key] == pytest.approx(np.hypot(14 - f / 3, 1.864))
    for row in [*out["frames"], out["full"]]:
        groups = row["groups"]
        assert sum(groups[k]["n"] for k in ("1.5", "5", "10", "15")) == groups["all"]["n"]
