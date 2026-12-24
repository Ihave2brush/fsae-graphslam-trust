"""Solve each measurement prefix independently. Run with PYTHONPATH=src:scripts."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from trust_final import batch, run

from fsae_graphslam.core import linearize, unpack
from fsae_graphslam.simulation import errors, rms
from fsae_graphslam.trackdrive import lap
from fsae_graphslam.trust import Loss


def solve(view, model, params, truth, stride=1):
    d = view.data
    x, info = run.fit(d, model, "GN", params)
    row = {k: info[k] for k in ("reason", "iterations", "initial")}
    if x is None:
        return row
    poses, landmarks = unpack(d, x)
    pos, _, delta = errors(d, x, (truth[0][: len(poses)], truth[1][view.landmarks]))
    residual = linearize(d, x)[0]
    cut = len(d.odom) * 3
    loss = Loss.prepare(d.obs, model, **params)
    _, weights = loss.terms(residual, cut)
    current = d.pose == len(poses) - 1
    row.update(
        map=float(rms(delta)),
        position=float(rms(pos[1:])),
        poses=poses[np.unique(np.r_[np.arange(0, len(poses), stride), len(poses) - 1])]
        .round(7)
        .tolist(),
        residuals=np.linalg.norm(residual[cut:].reshape(-1, 2)[current], axis=1).round(8).tolist(),
        cones=landmarks.round(7).tolist(),
        weights=weights[current].round(9).tolist(),
    )
    return row


def export(case):
    graph = json.loads(Path("configs/replay_cases.json").read_text())[case]
    sample = lap(*graph[1:]) if case == "circuit" else run.sample(*graph)
    stride = 1 if case == "burst" else run.PLAN["look"]["stride"]
    d = sample.view.data
    models = ["M1", "M2", "M5-CAL"]
    jobs = {
        name: (model, p)
        for name, model, method, p in batch("holdout")[1]
        if name in models and method == "GN"
    }
    assigned = sample.view.landmarks[d.cone]
    original = sample.raw.cone[sample.view.rows]
    if np.count_nonzero(original != assigned) != sample.audit["changed"]:
        raise ValueError("Inconsistent association audit")
    global context
    context = (sample, models, jobs, assigned, original, stride)
    indices = sorted(set(range(0, len(d.time_s), stride)) | {len(d.time_s) - 1})
    with ProcessPoolExecutor(12, mp_context=get_context("fork")) as pool:
        frames = list(pool.map(frame, indices))
    return dict(
        graph=graph,
        stride=stride,
        side=np.where(sample.geometry.orange, 0, sample.geometry.side).tolist(),
        hash=sample.audit["hash"],
        models=models,
        truth=sample.truth[0].tolist(),
        cones=sample.truth[1].tolist(),
        frames=frames,
    )


def frame(f):
    sample, models, jobs, assigned, original, stride = context
    d = sample.view.data
    view = run.prefix(sample.view, f + 1)
    obs = [
        [int(original[i]), int(assigned[i]), float(np.linalg.norm(d.obs[i]))]
        for i in np.flatnonzero(d.pose == f)
    ]
    rows = [solve(view, *jobs[m], sample.truth, stride) for m in models] if view else []
    return dict(
        frame=f,
        time=float(d.time_s[f]),
        obs=obs,
        ids=view.landmarks.tolist() if view else [],
        rows=rows,
    )


if __name__ == "__main__":
    from verify_replay import verify

    for case in sys.argv[1:] or json.loads(Path("configs/replay_cases.json").read_text()):
        print("Solving", case, flush=True)
        data = export(case)
        path = Path("docs/data") / (case + ".js")
        content = "const replay=" + run.encode(data).decode() + ";\n"
        verify(data)
        path.write_text(content)
