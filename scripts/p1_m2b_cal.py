"""M2b-CAL paired screen. Keep the archived P1 scheduler and its inputs immutable."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path

import p1_trust_parallel as parallel
import p1_trust_run as run

ROOT = Path("results/runs/20261218-trust-m2b-cal")
CFG = json.loads((ROOT / "config.json").read_text())
P = CFG["params"]
PLAN = run.PLAN
JOBS = [(f"M2b-CAL-{m}", "M2b", m, P) for m in PLAN["methods"]]
GRAPHS = list(product(CFG["tracks"], PLAN["scenarios"], PLAN["validation"]))


def verify(g):
    s = run.sample(*g)
    result = {}
    for name, model, m, p in JOBS:
        value = run.evaluate(s, partial(run.fit, model=model, method=m, p=p))
        result[name] = run.digest(run.encode(value))
    return [s.audit["hash"], result]


def probe(dest, cpus, n):
    gs = [
        ("T1-S0", scene, 501 + i)
        for i, scene in enumerate(list(PLAN["scenarios"]) + ["clean", "burst", "mixed", "drift"])
    ]
    os.sched_setaffinity(0, {min(cpus)})
    try:
        serial = list(map(verify, gs))
    finally:
        os.sched_setaffinity(0, cpus)
    with ProcessPoolExecutor(max_workers=n) as pool:
        multi = list(pool.map(verify, gs))
    if serial != multi:
        raise ValueError("parallel evaluation differs")
    run.check_or_save(dest / "parity.json", dict(graphs=gs, results=serial))


def short(dest):
    for g in product(PLAN["groups"]["V1"], ["clean", "burst"], PLAN["development"]):
        path = dest / "short" / (run.key(g) + ".json.gz")
        if path.exists():
            continue
        s = run.sample(*g)
        rows = []
        for f in PLAN["short_frames"]:
            u = run.prefix(s.view, f)
            if u is None:
                rows.append(dict(frames=f, reason="empty"))
                continue
            for m in PLAN["short_methods"]:
                x, info = run.fit(u.data, "M2b", m, P)
                rows.append(
                    dict(frames=f, method=m, state=None if x is None else x.tolist(), **info)
                )
        run.save(path, dict(graph=g, hash=s.audit["hash"], rows=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["probe", "screen"])
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    n = CFG["workers"]
    cpus = os.sched_getaffinity(0)
    quota = Path("/sys/fs/cgroup/cpu.max")
    limit = quota.read_text().split() if quota.exists() else None
    print("CPU", sorted(cpus), "quota", limit, flush=True)
    if len(cpus) < n or (limit and limit[0] != "max" and int(limit[0]) < n * int(limit[1])):
        raise ValueError("insufficient CPUs")
    if any(os.getenv(k + "_NUM_THREADS") != "1" for k in ("OMP", "MKL", "OPENBLAS")):
        raise ValueError("require single-thread BLAS")
    version = run.version()
    for path in (Path(__file__), Path(parallel.__file__)):
        version["hashes"][path.name] = run.digest(path.read_bytes())
    version.pop("commit")
    if (
        len(set(GRAPHS)) != 200
        or len(GRAPHS) != 200
        or P != dict(phi0=16, epsilon=0.25, r0=15, gamma=1.5)
    ):
        raise ValueError("unexpected screen")
    run.check_or_save(
        args.dest / "manifest.json",
        dict(config=CFG, version=version, cpus=sorted(cpus), quota=limit),
    )
    if args.mode == "probe":
        probe(args.dest, cpus, n)
    else:
        if not (args.dest / "parity.json").is_file():
            raise ValueError("run probe first")
        parallel.dispatch(args.dest / "graphs", GRAPHS, JOBS, n)
        os.sched_setaffinity(0, {min(cpus)})
        short(args.dest)


if __name__ == "__main__":
    main()
