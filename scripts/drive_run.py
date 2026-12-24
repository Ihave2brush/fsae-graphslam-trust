"""T4 runs. First map optimization, then continuous localization on sealed per-model maps."""

import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import p1_trust_parallel as parallel
import pandas as pd
from trust_final import CFG, ROOT, batch, run
from trust_final_report import endpoints, summarize

from fsae_graphslam.core import unpack, wrap
from fsae_graphslam.frozen_map import Stream, localize
from fsae_graphslam.observations import prefix
from fsae_graphslam.trackdrive import NAME, course, lap

BASE = ROOT / "drive"
MAP = BASE / "mapping"
LOC = BASE / "localization"
JOBS = [j for j in batch("holdout")[1] if j[0] in ("M1", "M2", "M5-CAL")]
GRAPHS = list(product([NAME], run.PLAN["scenarios"], CFG["trackdrive"]))
CASES = list(product(CFG["continuous"], CFG["trackdrive"][:3], range(3)))


def generate(name, scene, seed):
    assert name == NAME
    return lap(scene, seed)


def mapping():
    # Reuse the standard schedule and ID permutation audit with the T4 simulator.
    run.sample = generate
    course()
    parallel.dispatch(MAP, GRAPHS, JOBS, CFG["workers"])
    files = {str(p.relative_to(MAP)): run.digest(p.read_bytes()) for p in MAP.glob("*/*.json.gz")}
    assert len(files) == 120
    run.check_or_save(MAP / "complete.json", files)
    df = endpoints(MAP, GRAPHS, JOBS)
    summarize(df, MAP, lambda _: "M5-CAL")


def frozen(scene, seed, name):
    key = run.key((NAME, scene, seed))
    ref = key + "/" + name + ".json.gz"
    raw = (MAP / ref).read_bytes()
    assert run.digest(raw) == json.loads((MAP / "complete.json").read_bytes())[ref]
    item = json.loads(gzip.decompress(raw))
    full = item["value"]["full"]
    if "state" not in full:
        return None
    s = lap(scene, seed)
    assert item["hash"] == s.audit["hash"]
    view = prefix(s.view, len(s.view.data.time_s))
    poses, m = unpack(view.data, np.array(full["state"]))
    m.flags.writeable = False
    # Color on first detection, attached to assigned map slots. No coordinates from truth.
    _, first = np.unique(view.data.cone, return_index=True)
    color = np.where(s.geometry.orange, 0, s.geometry.side)
    return m, color[s.raw.cone[view.rows[first]]], poses[-1]


def stream(s):
    d = s.view.data
    color = np.where(s.geometry.orange, 0, s.geometry.side)
    a = Stream(d.odom, d.Wo, d.pose, d.obs, d.Wm, color[s.raw.cone[s.view.rows]])
    # Use row pairs as a controlled association fault, never as a matching hint.
    faults = {}
    for _, frame, i, j, *_ in s.audit.get("events", []):
        faults.setdefault(frame, []).append((i, j))
    return a, faults


def execute(case, timed):
    scene, seed, index = case
    name, model, _, params = JOBS[index]
    dest = LOC / f"{scene}_{seed}_{name}"
    out = dest / ("timing.json" if timed else "estimate.json.gz")
    if out.exists():
        return
    start = frozen(scene, seed, name)
    if start is None:
        run.save(out, dict(status="mapping_failed"))
        return
    world, colors, anchor = start
    seal = run.digest(world.tobytes())
    laps = []
    for number in range(2, 11):
        checkpoint = dest / f"{number}-{'bench' if timed else 'solve'}.json.gz"
        if checkpoint.exists():
            rec = json.loads(gzip.decompress(checkpoint.read_bytes()))
            assert rec["seal"] == seal and rec["start"] == anchor.tolist()
        else:
            s = lap(scene, seed, number)
            a, faults = stream(s)
            times = []
            last = None
            for rep in range(4 if timed else 1):
                t = perf_counter()
                rows = localize(a, world, colors, anchor, model, params, faults)
                elapsed = 1000 * (perf_counter() - t)
                digest = run.digest(run.encode(rows))
                if last is not None:
                    assert digest == last
                last = digest
                if rep:
                    times.append(elapsed / len(rows))
            assert run.digest(world.tobytes()) == seal
            rec = dict(
                lap=number,
                seal=seal,
                start=anchor.tolist(),
                end=rows[-1][1:4],
                hash=digest,
                input=s.audit["hash"],
                updates=len(rows),
            )
            if timed:
                rec.update(trials=times, ms=median(times))
            else:
                bench = json.loads(gzip.decompress((dest / f"{number}-bench.json.gz").read_bytes()))
                assert all(bench[k] == json.loads(run.encode(v)) for k, v in rec.items())
                delta = np.array([r[1:4] for r in rows]) - s.truth[0][[r[0] for r in rows]]
                errors = np.linalg.norm(delta[:, :2], axis=1) * 100
                yaw = np.degrees(wrap(delta[:, 2]))
                matched = np.array([r[4] for r in rows])
                rec.update(
                    rows=rows,
                    ms=bench["ms"],
                    position_cm=errors.tolist(),
                    heading=yaw.tolist(),
                    pos_cm=float(np.sqrt(np.mean(errors**2))),
                    heading_deg=float(np.sqrt(np.mean(yaw**2))),
                    failed=sum(r[7] in ("failed", "odometry") for r in rows),
                    matched=int(matched.sum()),
                    observed=sum(r[5] for r in rows),
                    changed=sum(r[6] for r in rows),
                    unmatched_updates=int(sum(matched == 0)),
                    reacquired=int(np.sum((matched[:-1] == 0) & (matched[1:] > 0))),
                )
            run.save(checkpoint, rec)
        anchor = np.array(rec["end"])
        laps.append({k: v for k, v in rec.items() if k not in ("rows", "position_cm", "heading")})
        print(scene, seed, name, number, rec["ms"], flush=True)
    run.save(out, dict(status="complete", laps=laps))


def solve(case):
    execute(case, False)


def localization():
    course()
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        for case in CASES:
            execute(case, True)
    finally:
        os.sched_setaffinity(0, cpus)
    with ProcessPoolExecutor(CFG["workers"]) as pool:
        list(pool.map(solve, CASES))
    results = []
    for scene, seed, i in CASES:
        name = JOBS[i][0]
        f = LOC / f"{scene}_{seed}_{name}" / "estimate.json.gz"
        item = json.loads(gzip.decompress(f.read_bytes()))
        for row in item.get("laps", [{}] * 9):
            results.append(dict(scene=scene, seed=seed, model=name, status=item["status"], **row))
    assert len(results) == 243
    pd.DataFrame(results).to_csv(LOC / "laps.csv", index=False)


if __name__ == "__main__":
    assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("MKL", "OMP", "OPENBLAS"))
    version = run.version()
    version.pop("commit")
    run.check_or_save(
        BASE / "manifest.json",
        dict(
            config=CFG,
            version=version,
            graphs=GRAPHS,
            jobs=JOBS,
            cases=CASES,
            source=run.digest(Path(__file__).read_bytes()),
        ),
    )
    {"map": mapping, "loc": localization}[sys.argv[1]]()
