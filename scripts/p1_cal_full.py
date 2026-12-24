"""Run only the complement of both frozen CAL screens."""

import json
import os
import sys
from pathlib import Path

import p1_cal as gm
import p1_m2b_cal as huber
import p1_trust_parallel as parallel
import p1_trust_run as run

ROOT = Path("results/runs/20261218-trust-cal-full")
FORMAL = ROOT.parent / "20261217-trust-formal"
SIZES = dict(V2=320, V3=240, V4=120, V5=40, V6a=40, V6b=40)
JOBS = huber.JOBS + gm.JOBS


def read(p):
    return json.loads(p.read_bytes())


def matrix():
    assert gm.GRAPHS == huber.GRAPHS and len(set(gm.GRAPHS)) == 200
    assert gm.P == huber.P == dict(phi0=16, epsilon=0.25, r0=15, gamma=1.5)
    done = set(gm.GRAPHS)
    for source in (gm, huber):
        assert read(source.ROOT / "data/manifest.json")["config"] == source.CFG
        assert set(read(source.ROOT / "data/graphs/benchmarks.json")) == set(map(run.key, done))
    groups = {}
    for stage in run.PLAN["groups"]:
        gs = list(run.graphs(stage))
        assert set(map(run.key, gs)) == set(read(FORMAL / stage / "complete.json"))
        groups[stage] = [g for g in gs if g not in done]
    assert not groups.pop("V1")
    assert {k: len(v) for k, v in groups.items()} == SIZES
    assert len(done.union(*groups.values())) == 1000
    return groups


def main(stage):
    if not __debug__:
        raise RuntimeError("assertions required")
    cpus = sorted(os.sched_getaffinity(0))
    assert len(cpus) >= 12 and cpus[0] == 0
    assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("OMP", "OPENBLAS", "MKL"))
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists():
        q, t = quota.read_text().split()
        assert q == "max" or int(q) >= 12 * int(t)
    version = run.version()
    revision = version.pop("commit")
    for source in (gm, huber):
        prior = read(source.ROOT / "data/manifest.json")["version"]
        for k in version:
            if k != "hashes":
                assert prior[k] == version[k]
        for k, v in version["hashes"].items():
            assert prior["hashes"][k] == v
        for mod in (source, parallel):
            p = Path(mod.__file__)
            assert prior["hashes"][p.name] == run.digest(p.read_bytes())
    gs = matrix()[stage]
    folder = ROOT / stage
    manifest = folder / "manifest.json"
    if manifest.exists():
        revision = read(manifest)["revision"]
    run.check_or_save(
        manifest,
        dict(
            revision=revision,
            version=version,
            graphs=gs,
            jobs=JOBS,
            source=run.digest(Path(__file__).read_bytes()),
            workers=12,
            cpus=cpus,
        ),
    )
    print(stage, len(gs), "graphs, timing CPU 0 then 12 workers", flush=True)
    parallel.dispatch(folder, gs, JOBS, 12)


if __name__ == "__main__":
    main(sys.argv[1])
