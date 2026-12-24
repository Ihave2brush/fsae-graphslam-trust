import hashlib
import json

from tools.build_benchmark import ROOT, avg, common, paired, read

MANIFEST = json.loads((ROOT / "results/manifests/source.json").read_text())


def test_holdout_ablation():
    rows = read("holdout", MANIFEST)
    matched = common(paired(rows, ("M1", "M2", "M4", "M5", "M5-CAL"), 120))
    assert len(matched) == 101
    assert round(avg(matched, "M4"), 2) == 10.51
    assert round(avg(matched, "M5-CAL"), 2) == 11.33
    assert sum(float(g["M5-CAL"]["map_cm"]) < float(g["M4"]["map_cm"]) for g in matched) == 23


def test_fixture_integrity():
    for path, digest in MANIFEST["fixtures"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path


def test_featured_lap():
    cases = json.loads((ROOT / "configs/replay_cases.json").read_text())
    track, scene, seed = cases["circuit"]
    groups = paired(read("circuit", MANIFEST), ("M1", "M2", "M5-CAL"), 40)
    burst = [g for g in groups if g["M2"]["scene"] == scene]
    assert len(common(burst)) == len(burst) == 5
    assert round(avg(burst, "M2"), 2) == 26.57
    assert round(avg(burst, "M5-CAL"), 2) == 19.94
    gains = {
        int(g["M2"]["seed"]): 1 - float(g["M5-CAL"]["map_cm"]) / float(g["M2"]["map_cm"])
        for g in burst
    }
    assert sum(gain > 0 for gain in gains.values()) == 4
    assert max(gains, key=gains.get) == seed
    assert round(100 * gains[seed], 1) == 79.8
    archive = json.loads((ROOT / "results/manifests/circuit.json").read_text())
    featured = next(g for g in burst if int(g["M2"]["seed"]) == seed)
    for model, entry in archive.items():
        assert entry["graph"] == [track, scene, seed]
        assert abs(entry["rows"][-1]["map"] * 100 - float(featured[model]["map_cm"])) < 1e-6


def test_replay_report_wins():
    models = ("M1", "M2", "M5-CAL")
    rows = (r for r in read("main", MANIFEST) if r["method"] == "GN" and r["model"] in models)
    groups = common(paired(rows, models, 1000))
    expected = {
        "burst": (105, 123, 40.5),
        "isolated": (86, 125, 22.8),
        "clean": (49, 125, -3.1),
        "drift": (38, 116, -7.8),
    }
    for scene, (wins, count, reduction) in expected.items():
        subset = [g for g in groups if g["M2"]["scene"] == scene]
        assert len(subset) == count
        assert sum(float(g["M5-CAL"]["map_cm"]) < float(g["M2"]["map_cm"]) for g in subset) == wins
        assert round(100 * (1 - avg(subset, "M5-CAL") / avg(subset, "M2")), 1) == reduction
