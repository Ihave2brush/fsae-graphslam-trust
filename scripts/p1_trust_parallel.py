"""Frozen P1 validation. Serial benchmark first, process pool second."""

import argparse
import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import p1_trust_run as run

PREVIOUS = {"V5": "V4", "V6a": "V5", "V6b": "V6a"}
WIDTHS = (1, 4, 8, 12, 16)


def unique_jobs(stage, chosen):
    seen = set()
    for model, method, label, params in run.jobs(stage, chosen):
        key = model, method, run.encode(params)
        if key not in seen:
            seen.add(key)
            yield f"{model}-{method}-{label}", model, method, params


def benchmark(folder, graph, jobs):
    path = folder / run.key(graph) / "benchmark.json"
    sample = run.sample(*graph)
    identity = dict(graph=list(graph), hash=sample.audit["hash"], jobs=json.loads(run.encode(jobs)))
    if not path.exists():
        trials = {name: run.timed(sample.view.data, m, a, p) for name, m, a, p in jobs}
        run.save(path, dict(**identity, timings=trials))
    record = json.loads(path.read_bytes())
    if any(record.get(k) != v for k, v in identity.items()):
        raise ValueError("benchmark identity changed")
    return run.digest(path.read_bytes())


def replay(sample, model, method, params, value):
    """Confirm both original orderings on one CPU without changing the reported outcome."""
    import numpy as np

    d = sample.view.data
    u = run.prefix(sample.view, len(d.time_s))
    keys = sample.view.landmarks[d.cone]
    if (
        np.array_equal(d.cone, u.data.cone)
        or not np.array_equal(keys, u.landmarks[u.data.cone])
        or not all(
            np.array_equal(getattr(d, k), getattr(u.data, k))
            for k in ("time_s", "odom", "Q", "pose", "obs", "R")
        )
    ):
        raise ValueError("not a pure landmark permutation")
    fit = partial(run.fit, model=model, method=method, p=params)
    _, info = fit(d)
    full = run.evaluate(sample, fit, timeline=False)["full"]
    if any(t["reason"] != info["reason"] for t in value["timing"]["trials"]) or (
        run.encode(full) != run.encode(value["full"])
    ):
        raise ValueError("serial replay mismatch")
    return dict(
        timed=info["reason"],
        evaluated=full["reason"],
        reordered_rows=int(np.count_nonzero(d.cone != u.data.cone)),
        full_hash=run.digest(run.encode(full)),
    )


def solve(graph, *, folder, jobs, hashes):
    directory = folder / run.key(graph)
    data = (directory / "benchmark.json").read_bytes()
    if run.digest(data) != hashes[run.key(graph)]:
        raise ValueError("benchmark changed")
    bench = json.loads(data)
    sample = run.sample(*graph)
    if bench["hash"] != sample.audit["hash"] or bench["graph"] != list(graph):
        raise ValueError("sample changed")
    differences = []
    for name, model, method, params in jobs:
        path = directory / (name + ".json.gz")
        timing = bench["timings"][name]
        if not path.exists():
            value = run.evaluate(sample, partial(run.fit, model=model, method=method, p=params))
            value["timing"] = timing
            run.save(path, dict(graph=graph, hash=bench["hash"], value=value))
        saved = json.loads(gzip.decompress(path.read_bytes()))
        if (
            saved["graph"] != list(graph)
            or saved["hash"] != bench["hash"]
            or saved["value"]["timing"] != timing
            or len(timing["trials"]) != 3
        ):
            raise ValueError(f"timing or solver mismatch: {path}")
        if any(t["reason"] != saved["value"]["full"]["reason"] for t in timing["trials"]):
            differences.append((path, model, method, params))
    return graph, differences


def dispatch(folder, graphs, jobs, workers):
    if not graphs or len(set(graphs)) != len(graphs):
        raise ValueError("empty or duplicate graph")
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        hashes = {run.key(g): benchmark(folder, g, jobs) for g in graphs}
    finally:
        os.sched_setaffinity(0, cpus)
    run.check_or_save(folder / "benchmarks.json", hashes)
    worker = partial(solve, folder=folder, jobs=jobs, hashes=hashes)
    checks = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (graph, differences) in enumerate(pool.map(worker, graphs), 1):
            if differences:
                checks.append((graph, differences))
            print(folder.name, i, run.key(graph), flush=True)
    audit = {}
    try:
        os.sched_setaffinity(0, {min(cpus)})
        for graph, differences in checks:
            sample = run.sample(*graph)
            for path, model, method, params in differences:
                value = json.loads(gzip.decompress(path.read_bytes()))["value"]
                audit[str(path.relative_to(folder))] = replay(sample, model, method, params, value)
    finally:
        os.sched_setaffinity(0, cpus)
    run.check_or_save(folder / "order_replays.json", audit)


def probe_one(i):
    # Historical seeds only. Hash the entire state and iteration history.
    g = ("T1-S0", ("clean", "burst", "mixed", "drift")[i % 4], 501 + i // 4)
    s = run.sample(*g)
    x, info = run.fit(s.view.data, "M5", "LM", run.PLAN["fixed"])
    return run.digest(run.encode([g, s.audit["hash"], None if x is None else x.tolist(), info]))


def probe(path):
    measurements = {}
    reference = None
    for n in WIDTHS:
        t = perf_counter()
        if n == 1:
            values = list(map(probe_one, range(96)))
            reference = values
        else:
            with ProcessPoolExecutor(max_workers=n) as pool:
                values = list(pool.map(probe_one, range(96)))
        measurements[n] = perf_counter() - t
        print(n, measurements[n], flush=True)
        if reference != values:
            raise ValueError(f"numerical mismatch at {n}")
    best = min((8, 12), key=measurements.get)
    if measurements[best] >= measurements[1]:
        raise ValueError("no parallel speedup")
    run.save(path, dict(seconds=measurements, workers=best, hashes=reference))


def execute(root, stage, workers):
    if workers not in (8, 12) or stage not in PREVIOUS:
        raise ValueError("unsupported parallel stage or width")
    if any(
        os.environ.get(k) != "1"
        for k in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
        )
    ):
        raise ValueError("single-thread BLAS required")
    if json.loads((root / "manifest.json").read_bytes()) != run.version():
        raise ValueError("source or environment changed")
    frozen = json.loads((root / "frozen.json").read_bytes())
    if frozen != run.freeze_record(root):
        raise ValueError("invalid freeze")
    run.completed(root, PREVIOUS[stage])
    folder = root / stage
    plan = dict(
        workers=workers,
        timing_cpu=min(os.sched_getaffinity(0)),
        scheduler=run.digest(Path(__file__).read_bytes()),
        freeze=run.digest(run.encode(frozen)),
    )
    if folder.exists() and not (folder / "parallel.json").exists():
        raise ValueError("refusing to mix serial and parallel runs")
    original = folder / "parallel.json"
    # Only the published V5 scheduler can migrate to the dual-order verification.
    prior = "e69e6a8ddea7551671580ab8979b1fea26c395aa395679486cb64a68553c5f57"
    if (
        stage == "V5"
        and original.exists()
        and original.read_bytes() == run.encode(plan | {"scheduler": prior})
    ):
        run.check_or_save(folder / "continuation.json", plan)
    else:
        run.check_or_save(original, plan)
    jobs = list(unique_jobs(stage, frozen["selection"]["chosen"]))
    dispatch(folder, run.partition(stage), jobs, workers)
    # The frozen runner reads existing numerical artifacts and builds its original seals.
    run.execute(root, stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("stage", choices=["probe", *PREVIOUS])
    args = parser.parse_args()
    result = args.root / "scaling.json"
    if args.stage == "probe":
        probe(result)
    else:
        execute(args.root, args.stage, json.loads(result.read_bytes())["workers"])
