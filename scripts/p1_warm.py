"""E4-A-L fixed-parameter pilot. Raw diagnostics are separate from single-core timing."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from fsae_graphslam.core import apply, linearize
from fsae_graphslam.observations import prefix
from fsae_graphslam.simulation import errors, rms
from fsae_graphslam.trust import MODELS, Loss, optimize_trust
from fsae_graphslam.trust_data import sample
from fsae_graphslam.trust_plan import PLAN
from fsae_graphslam.trust_warm import MODES, History, seed_state
from fsae_graphslam.warm_schedule import dispatch, pin

BASE = Path("results/runs/20261217-trust-formal")
PILOT = ("burst", 18023)
CASES = [PILOT] + [
    (c, s) for c in ("clean", "burst") for s in PLAN["validation"] if (c, s) != PILOT
]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def cold(s, folder, model, method):
    index = folder / "index.json"
    seal = json.loads((folder.parent / "complete.json").read_bytes())
    assert sha(index.read_bytes()) == seal[folder.name]
    rec = json.loads(index.read_bytes())
    assert rec["hash"] == s.audit["hash"]
    file = folder / f"{model}-{method}-fixed.json.gz"
    raw = file.read_bytes()
    assert sha(raw) == rec["files"][str(file.relative_to(BASE))]
    obj = json.loads(gzip.decompress(raw))["value"]
    return {r["frame"]: r for r in [*obj["frames"], obj["full"]]}


def obs(d, x, loss):
    cut = len(d.odom) * 3
    r = linearize(d, x)[0]
    z = r[cut:].reshape(-1, 2)
    raw = apply(np.linalg.inv(d.Wm), z)
    w = loss.terms(r, cut)[1]
    return np.column_stack([np.linalg.norm(raw, axis=1), np.linalg.norm(z, axis=1), w])


def sequence(s, model, method, mode, ref, timing=False, stop=145):
    prev = None
    rows = []
    arrays = {}
    for f in range(5, stop + 1, 5):
        u = prefix(s.view, f + 1)
        d, ids = u.data, u.landmarks
        j = int(np.flatnonzero(s.geometry.original[ids] == 2)[0])
        trail = []
        offset = 3 * f + 2 * j

        def watch(state, trail=trail, offset=offset):
            trail.append(state[offset : offset + 2].copy())

        source = None if prev is None else prev.frame
        t = perf_counter_ns()
        x0 = seed_state(d, ids, mode, prev)
        t1 = perf_counter_ns()
        x, info = optimize_trust(
            d, x0, model, PLAN["fixed"], method, trace=None if timing else watch, **PLAN["solver"]
        )
        t2 = perf_counter_ns()
        ok = info["reason"] in ("step", "gradient")
        if ok and mode != "W0":
            prev = History.success(d, ids, x)
        t3 = perf_counter_ns()
        row = dict(
            frame=f,
            source=source,
            ok=ok,
            reason=info["reason"],
            detail=info["detail"],
            iterations=info["iterations"],
            rejected=info["rejected"],
            initial=sha(x0.tobytes()),
            final=sha(x.tobytes()),
        )
        if timing:
            row.update(init_ms=(t1 - t) / 1e6, solve_ms=(t2 - t1) / 1e6, total_ms=(t3 - t) / 1e6)
        if mode == "W0":
            old = ref[f]
            assert (old["initial"], old["reason"], old["iterations"]) == (
                row["initial"],
                row["reason"],
                row["iterations"],
            ), (model, method, f)
            assert ok == ("map" in old)
            if ok and "state" in old:
                np.testing.assert_array_equal(x, old["state"])
        if not timing:
            truth = (s.truth[0][: f + 1], s.truth[1][ids])
            hist = info["history"]
            assert len(hist) == len(trail)
            loss = Loss.prepare(d.obs, model, **PLAN["fixed"])
            initial, final = obs(d, x0, loss), obs(d, x, loss)
            target = truth[1][j]
            hit = d.cone == j
            bad = s.raw.cone[u.rows] != ids[d.cone]
            near = np.linalg.norm(d.obs, axis=1) < 10
            row.update(
                init_err=np.linalg.norm(x0[offset : offset + 2] - target),
                cone_x=x[offset],
                cone_y=x[offset + 1],
                cone_err=np.linalg.norm(x[offset : offset + 2] - target),
                cost=hist[-1]["cost"],
                grad=hist[-1]["gradient"],
            )
            for key, sel in [("near", near & ~bad), ("far", ~near & ~bad), ("wrong", bad)]:
                m = hit & sel
                row[key] = int(m.sum())
                if m.any():
                    row[key + "_w"] = np.median(final[m, 2])
                    row[key + "_w0"] = np.median(initial[m, 2])
            if ok:
                a, b, e = errors(d, x, truth)
                row.update(
                    map=rms(e),
                    position=rms(a[1:]),
                    heading=rms(b[1:]),
                    worst=max(e),
                    rest=rms(np.delete(e, j)),
                )
                if mode == "W0":
                    np.testing.assert_allclose(row["map"], ref[f]["map"], rtol=1e-10)
            arrays[f"x{f}"] = np.stack([x0, x])
            arrays[f"id{f}"] = ids
            arrays[f"obs{f}"] = np.column_stack(
                [
                    u.rows,
                    ids[d.cone],
                    bad,
                    np.linalg.norm(d.obs, axis=1),
                    loss.scale,
                    initial,
                    final,
                ]
            )
            arrays[f"h{f}"] = np.column_stack(
                [
                    trail,
                    [
                        [
                            v.get(k, np.nan)
                            for k in (
                                "cost",
                                "gradient",
                                "step_inf",
                                "damping",
                                "trial",
                                "accepted",
                            )
                        ]
                        for v in hist
                    ],
                ]
            )
        rows.append(row)
    return rows, arrays


def write(path, obj):
    with path.open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(obj, default=lambda x: x.item(), allow_nan=False).encode(), mtime=0
            )
        )


def run(model, stage, dest):
    timing = stage == "timing"
    cases = {"pilot": CASES[:1], "rest": CASES[1:], "timing": CASES}[stage]
    for case, seed in cases:
        s = sample("E4-A-L", case, seed)
        assert len(s.raw.time_s) == 146
        folder = BASE / "V1" / f"E4-A-L__{case}__{seed}"
        for method in PLAN["methods"]:
            ref = cold(s, folder, model, method)
            for mode in MODES:
                name = f"{case}-{seed}-{model}-{method}-{mode}"
                rows, arrays = sequence(s, model, method, mode, ref, timing)
                result = dict(
                    name=name,
                    hash=s.audit["hash"],
                    cpu=next(iter(os.sched_getaffinity(0))),
                    rows=rows,
                )
                if timing:
                    other = (
                        dest.parent
                        / ("pilot" if (case, seed) == PILOT else "rest")
                        / (name + ".json.gz")
                    )
                    original = json.loads(gzip.decompress(other.read_bytes()))
                    assert original["hash"] == result["hash"]
                    for a, b in zip(rows, original["rows"], strict=True):
                        assert all(
                            a[k] == b[k]
                            for k in ("initial", "final", "source", "reason", "iterations")
                        ), (name, a["frame"])
                else:
                    path = dest / "raw" / (name + ".npz")
                    with path.open("xb") as fp:
                        np.savez_compressed(fp, **arrays)
                    result["raw_sha256"] = sha(path.read_bytes())
                write(dest / (name + ".json.gz"), result)
        print(stage, model, case, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pilot", "rest", "timing"])
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    assert not sys.flags.optimize
    for key in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        assert os.environ.get(key) == "1", key
    dest = args.folder / args.stage
    dest.mkdir()
    if args.stage == "timing":
        pin(0)
        for model in MODELS:
            run(model, args.stage, dest)
    else:
        (dest / "raw").mkdir()
        dispatch(run, args.stage, dest)
    files = sorted(dest.glob("*.json.gz"))
    assert len(files) == dict(pilot=56, rest=504, timing=560)[args.stage]
    (dest / "complete.json").write_text(
        json.dumps(
            dict(
                revision=os.environ.get("FSAE_REVISION"),
                files={p.name: sha(p.read_bytes()) for p in files},
            ),
            indent=2,
        )
        + "\n"
    )
