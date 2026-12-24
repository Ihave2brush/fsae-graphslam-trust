"""T4: re-evaluate only the six archived iteration caps, with a shared GN trajectory."""

import gzip
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from drive_run import JOBS, MAP, NAME, lap, prefix, run

from fsae_graphslam.simulation import errors, rms

OUT = Path("results/runs/20261221-t4-replay")
CASES = [
    ("drift", 20023),
    ("drift", 20071),
    ("drift", 20097),
    ("mixed", 20023),
    ("mixed", 20047),
    ("mixed", 20097),
]


def stop(history, cap, tol):
    # Mirror optimize_trust: gradient check precedes cap; no step is computed at cap.
    for i, row in enumerate(history):
        if row["gradient"] < tol:
            return i, "gradient"
        if i == cap:
            return i, "iteration_cap"
        if row["step_inf"] < tol:
            return i, "step"
    raise ValueError("trajectory shorter than requested")


def solve(case):
    scene, seed = case
    name, model, method, params = next(j for j in JOBS if j[0] == "M5-CAL")
    graph = (NAME, scene, seed)
    ref = run.key(graph) + "/M5-CAL.json.gz"
    path = MAP / ref
    seal = json.loads((MAP / "complete.json").read_bytes())[ref]
    assert run.digest(path.read_bytes()) == seal
    original = json.load(gzip.open(path))
    s = lap(scene, seed)
    assert original["graph"] == list(graph) and original["hash"] == s.audit["hash"]
    f = original["value"]["full"]
    del original
    assert f["detail"] == "iteration_cap" and f["iterations"] == 240
    u = prefix(s.view, len(s.view.data.time_s))
    d = u.data
    x0 = run.initialize(d, "median")
    assert run.digest(x0.tobytes()) == f["initial"] and d.count == 280
    print(case, "input verified", flush=True)
    states = []
    _, info = run.optimize_trust(
        d,
        x0,
        model,
        params,
        method,
        max_iter=1000,
        tol=1e-9,
        trace=lambda x: states.append(x.copy()),
    )
    h = info["history"]
    assert len(states) == len(h) and len(f["history"]) == 241
    for i, row in enumerate(f["history"]):
        assert all(h[i][k] == v for k, v in row.items()), (case, i)
    truth = s.truth[0], s.truth[1][u.landmarks]
    records = []
    for i, (x, row) in enumerate(zip(states, h, strict=True)):
        p, y, m = errors(d, x, truth)
        records.append(
            dict(
                scene=scene,
                seed=seed,
                i=i,
                cost=row["cost"],
                gradient=row["gradient"],
                step=row.get("step_inf"),
                map_cm=100 * rms(m),
                pos_cm=100 * rms(p[1:]),
                heading_deg=np.degrees(rms(y[1:])),
                max_cone_cm=100 * m.max(),
            )
        )
    selected = []
    snapshots = {}
    for cap, tol in [(240, 1e-9), (500, 1e-9), (1000, 1e-9), (240, 1e-6)]:
        i, reason = stop(h, cap, tol)
        if cap == 1000:
            assert i == info["iterations"] and reason == (info["detail"] or info["reason"])
        snapshots[str(i)] = states[i].tolist()
        movement = np.linalg.norm((states[i] - states[240])[-2 * d.count :].reshape(-1, 2), axis=1)
        selected.append(
            dict(
                **records[i],
                cap=cap,
                tol=tol,
                reason=reason,
                delta_mm=10 * (records[i]["map_cm"] - records[240]["map_cm"]),
                max_move_mm=1000 * movement.max(),
                rms_move_mm=1000 * rms(movement),
            )
        )
    run.check_or_save(
        OUT / f"{scene}-{seed}.json",
        dict(
            source=seal,
            hash=s.audit["hash"],
            initial=f["initial"],
            verified_rows=241,
            landmarks=u.landmarks.tolist(),
            states=snapshots,
            summary=selected,
            trace=records,
        ),
    )
    print(case, selected[2], flush=True)


if __name__ == "__main__":
    assert __debug__ and len(os.sched_getaffinity(0)) >= 6
    assert all(os.environ[k + "_NUM_THREADS"] == "1" for k in ("MKL", "OMP", "OPENBLAS"))
    old = pd.read_csv(MAP / "endpoints.csv")
    failed = old[(old.model == "M5-CAL") & (old.reason == "iteration_cap")]
    assert list(zip(failed.scene, failed.seed, strict=True)) == CASES
    run.check_or_save(
        OUT / "manifest.json",
        dict(
            version=run.version(),
            cases=CASES,
            jobs=JOBS,
            workers=6,
            source=run.digest(Path(__file__).read_bytes()),
        ),
    )
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(solve, CASES))
    rows = [json.loads((OUT / f"{scene}-{seed}.json").read_bytes()) for scene, seed in CASES]
    for key in ["summary", "trace"]:
        pd.DataFrame([r for item in rows for r in item[key]]).to_csv(
            OUT / f"{key}.csv", index=False
        )
