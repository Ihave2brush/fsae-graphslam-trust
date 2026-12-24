import gzip
import json
import os
from pathlib import Path

import pytest


@pytest.fixture
def parallel(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import p1_trust_parallel as parallel

    return parallel


def test_gate_and_jobs(parallel, tmp_path, monkeypatch):
    p = parallel
    fixed = p.run.PLAN["fixed"]
    chosen = {"M4": fixed, "M5": fixed}
    assert len(list(p.unique_jobs("V5", chosen))) == 14
    chosen["M5"] = fixed | {"gamma": 1.0}
    assert len(list(p.unique_jobs("V5", chosen))) == 20
    with pytest.raises(ValueError):
        p.execute(tmp_path, "V4", 8)
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(ValueError, match="BLAS"):
        p.execute(tmp_path, "V5", 8)
    with pytest.raises(ValueError, match="duplicate"):
        p.dispatch(tmp_path, [("a", "b", 0)] * 2, [], 2)


def test_two_phase_matches_serial(parallel, tmp_path, monkeypatch):
    p = parallel
    r = p.run
    graphs = [("T1-S0", "clean", 501), ("T1-S0", "burst", 501)]
    jobs = [("M5-LM-fixed", "M5", "LM", r.PLAN["fixed"])]
    original = r.timed
    parent, affinity = os.getpid(), os.sched_getaffinity(0)

    def timed(*args):
        assert os.getpid() == parent and len(os.sched_getaffinity(0)) == 1
        return original(*args)

    monkeypatch.setattr(r, "timed", timed)
    p.dispatch(tmp_path, graphs, jobs, 2)
    assert os.sched_getaffinity(0) == affinity
    for g in graphs:
        path = tmp_path / r.key(g) / "M5-LM-fixed.json.gz"
        obj = json.loads(gzip.decompress(path.read_bytes()))["value"]
        assert len(obj.pop("timing")["trials"]) == 3
        serial = r.evaluate(r.sample(*g), lambda d: r.fit(d, "M5", "LM", r.PLAN["fixed"]))
        assert r.encode(serial) == r.encode(obj)
    monkeypatch.setattr(r, "timed", lambda *args: pytest.fail("unexpected re-timing"))
    p.dispatch(tmp_path, graphs, jobs, 2)
    (tmp_path / r.key(graphs[0]) / "benchmark.json").write_text("{}")
    with pytest.raises(ValueError, match="identity"):
        p.dispatch(tmp_path, graphs, jobs, 2)
    assert os.sched_getaffinity(0) == affinity


def test_closed_loop_and_venues(parallel, tmp_path):
    p = parallel
    r = p.run
    graphs = [(r.partition(stage)[0][0], "clean", 501) for stage in p.PREVIOUS]
    jobs = [("M1-GN-fixed", "M1", "GN", r.PLAN["fixed"])]
    p.dispatch(tmp_path, graphs, jobs, 2)
    for g in graphs:
        path = tmp_path / r.key(g) / "M1-GN-fixed.json.gz"
        obj = json.loads(gzip.decompress(path.read_bytes()))["value"]
        obj.pop("timing")
        serial = r.evaluate(r.sample(*g), lambda d: r.fit(d, "M1", "GN", r.PLAN["fixed"]))
        assert ("before" in obj) == (g == graphs[0])
        assert r.encode(obj) == r.encode(serial)


def test_stage_seals_and_resume(parallel, monkeypatch, tmp_path):
    p = parallel
    r = p.run
    for name in ("OPENBLAS", "OMP", "MKL", "NUMEXPR"):
        monkeypatch.setenv(name + "_NUM_THREADS", "1")
    monkeypatch.setenv("FSAE_REVISION", "fixture")
    frozen = {"selection": {"chosen": {}}}
    r.save(tmp_path / "manifest.json", r.version())
    r.save(tmp_path / "frozen.json", frozen)
    monkeypatch.setattr(r, "freeze_record", lambda root: frozen)
    monkeypatch.setattr(r, "partition", lambda stage: [("T1-S0", "clean", 501)])
    monkeypatch.setattr(r, "jobs", lambda *args: [("M2", "GN", "fixed", r.PLAN["fixed"])])
    with pytest.raises(FileNotFoundError):
        p.execute(tmp_path, "V5", 8)
    assert not (tmp_path / "V5").exists()
    monkeypatch.setattr(r, "completed", lambda root, stage: [])
    monkeypatch.setattr(r, "contrasts", lambda records: [])
    p.execute(tmp_path, "V5", 8)
    seal = (tmp_path / "V5/complete.json").read_bytes()
    monkeypatch.setattr(r, "timed", lambda *args: pytest.fail("unexpected re-timing"))
    p.execute(tmp_path, "V5", 8)
    assert (tmp_path / "V5/complete.json").read_bytes() == seal
    with pytest.raises(ValueError, match="immutable"):
        p.execute(tmp_path, "V5", 12)


def test_handoff_waits_for_serial_commit(parallel, tmp_path, monkeypatch):
    import p1_trust_batch as batch

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(batch, "ROOT", tmp_path)
    parallel.run.save(tmp_path / "manifest.json", {"commit": "old"})
    monkeypatch.setattr(batch, "guard", lambda revision: None)

    def fake_git(*args):
        if args[0] == "diff":
            return "\n".join(f"scripts/p1_trust_{s}.py" for s in ("parallel", "batch", "handoff"))
        return "" if "V4" in args[-1] else "committed"

    monkeypatch.setattr(batch, "git", fake_git)
    with pytest.raises(RuntimeError, match="V4 must finish"):
        batch.run("scheduler")


def test_replay_requires_identical_physical_inputs_and_outputs(parallel):

    r = parallel.run
    s = r.sample("T1-S0", "clean", 501)
    params = r.PLAN["fixed"]
    with pytest.raises(ValueError, match="permutation"):
        parallel.replay(s, "M1", "LM", params, {})
    d = s.view.data
    s.view.landmarks[:] = s.view.landmarks[::-1].copy()
    d.cone[:] = d.count - 1 - d.cone
    value = r.evaluate(s, lambda data: r.fit(data, "M1", "LM", params), timeline=False)
    value["timing"] = r.timed(d, "M1", "LM", params)
    result = parallel.replay(s, "M1", "LM", params, value)
    assert result["reordered_rows"] > 0
    value["full"]["cost"] += 1
    with pytest.raises(ValueError, match="serial replay mismatch"):
        parallel.replay(s, "M1", "LM", params, value)
