"""List by default. Explicit stage execution only; see docs/p1_trust_run.md."""

import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import scipy

from fsae_graphslam.core import initialize
from fsae_graphslam.observations import prefix
from fsae_graphslam.trust import optimize_sqp, optimize_trust
from fsae_graphslam.trust_data import sample
from fsae_graphslam.trust_eval import DISTANCE_BASIS, evaluate
from fsae_graphslam.trust_plan import PLAN, graphs
from fsae_graphslam.trust_schedule import FIXED, jobs, select

STAGES = ("D1", "D2", "D3", *PLAN["groups"])


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, default=lambda x: x.item()).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    """Only a complete file can acquire its final name, even with concurrent writers."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(value)
    if path.suffix == ".gz":
        data = gzip.compress(data, compresslevel=3, mtime=0)
    with tempfile.NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, path)


def check_or_save(path, value):
    if path.exists():
        if path.read_bytes() != encode(value):
            raise ValueError(f"immutable artifact differs: {path}")
    else:
        save(path, value)


def version():
    sources = [
        Path(__file__).resolve().relative_to(Path.cwd()),
        *sorted(Path("src/fsae_graphslam").glob("*.py")),
        *sorted(Path("configs").glob("*.yaml")),
        Path("uv.lock"),
    ]
    return dict(
        commit=os.environ.get("FSAE_REVISION")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        distance_basis=DISTANCE_BASIS,
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        hashes={str(p): digest(p.read_bytes()) for p in sources},
        plan=PLAN,
    )


def fit(d, model, method, p):
    x0 = initialize(d, "median")
    if method == "SLSQP":
        x, info = optimize_sqp(d, x0, model, p, max_iter=PLAN["solver"]["max_iter"])
    else:
        x, info = optimize_trust(d, x0, model, p, method, **PLAN["solver"])
        if info["history"]:
            last = info["history"][-1]
            info.update(cost=last["cost"], gradient=last["gradient"])
    info["initial"] = digest(x0.tobytes())
    info.update(n=len(x0), K=len(d.obs))
    if info["reason"] not in ("success", "gradient", "step"):
        return None, info
    return x, info


def timed(d, model, method, p):
    fit(d, model, method, p)
    trials = []
    for _ in range(3):
        start = perf_counter()
        _, info = fit(d, model, method, p)
        trials.append(dict(ms=1000 * (perf_counter() - start), reason=info["reason"]))
    return dict(trials=trials, median_ms=median(r["ms"] for r in trials))


def short_cases(view):
    results = []
    for frames in PLAN["short_frames"]:
        u = prefix(view, frames)
        if u is None:
            results.append(dict(frames=frames, reason="empty"))
            continue
        for model in PLAN["models"]:
            for method in PLAN["short_methods"]:
                x, info = fit(u.data, model, method, FIXED)
                results.append(
                    dict(
                        frames=frames,
                        model=model,
                        method=method,
                        **info,
                        state=None if x is None else x.tolist(),
                        timing=timed(u.data, model, method, FIXED),
                    )
                )
    return results


def brief(result):
    full = result["full"]
    stats = {
        k: result[k]
        for k in (
            "success",
            "confirmed_m",
            "start",
            "relapse",
            "loss",
            "failed",
            "scheduled",
            "numerical_failed",
            "attempted",
        )
    }
    for k in (
        "reason",
        "detail",
        "iterations",
        "rejected",
        "position",
        "heading",
        "map",
        "initial",
        "end",
    ):
        if k in full:
            stats[k] = full[k]
    stats["median_ms"] = result["timing"]["median_ms"]
    return stats


def key(graph):
    return "__".join(map(str, graph))


def partition(stage):
    return list(graphs("D" if stage.startswith("D") else stage))


def run_graph(root, stage, graph, chosen):
    directory = root / stage / key(graph)
    index = directory / "index.json"
    if index.exists():
        record = json.loads(index.read_text())
        if record["graph"] != list(graph):
            raise ValueError("graph mismatch")
        for file, h in record["files"].items():
            if digest((root / file).read_bytes()) != h:
                raise ValueError("stale result")
        return record
    s = sample(*graph)
    data_hash = s.audit["hash"]
    prior = []
    if stage in ("D2", "D3"):
        for source in ["D1"] if stage == "D2" else ["D1", "D2"]:
            old = json.loads((root / source / key(graph) / "index.json").read_text())
            if old["hash"] != data_hash:
                raise ValueError("development data changed")
            prior.extend(old["rows"])
    files = {}

    def artifact(name, fn):
        path = directory / (name + ".json.gz")
        if not path.exists():
            save(path, dict(graph=graph, hash=data_hash, value=fn()))
        data = path.read_bytes()
        ref = str(path.relative_to(root))
        files[ref] = digest(data)
        obj = json.loads(gzip.decompress(data))
        if obj["graph"] != list(graph) or obj["hash"] != data_hash:
            raise ValueError("resume mismatch")
        return ref, obj["value"]

    artifact("audit", lambda: s.audit)
    if stage == "D1" and graph[1] in ("clean", "burst"):
        artifact("short", lambda: short_cases(s.view))
    rows = []
    for model, method, label, p in jobs(stage, chosen):
        previous = next(
            (
                r
                for r in prior + rows
                if (r["model"], r["method"], r["params"]) == (model, method, p)
            ),
            None,
        )
        if previous:
            ref = previous["file"]
            if digest((root / ref).read_bytes()) != previous["sha256"]:
                raise ValueError("source artifact changed")
            files[ref] = previous["sha256"]
            stats = previous["stats"]
        else:

            def compute(m=model, algo=method, params=p):
                result = evaluate(s, lambda d: fit(d, m, algo, params))
                result["timing"] = timed(s.view.data, m, algo, params)
                return result

            ref, result = artifact(f"{model}-{method}-{label}", compute)
            stats = brief(result)
        rows.append(
            dict(
                model=model,
                method=method,
                label=label,
                params=p,
                stats=stats,
                file=ref,
                sha256=files[ref],
            )
        )
    record = dict(graph=graph, hash=data_hash, files=files, rows=rows)
    save(index, record)
    return record


def completed(root, stage):
    seal = json.loads((root / stage / "complete.json").read_text())
    records = []
    for graph in partition(stage):
        data = (root / stage / key(graph) / "index.json").read_bytes()
        if digest(data) != seal[key(graph)]:
            raise ValueError("index changed")
        records.append(json.loads(data))
    return records


def choice(root):
    rows = {}
    for stage in ("D1", "D2"):
        for record in completed(root, stage):
            data = rows.setdefault(tuple(record["graph"]), {})
            for r in record["rows"]:
                if r["method"] == "LM":
                    data[r["model"], r["label"]] = r["stats"]
    return select(rows)


def paired(records, baseline=None):
    output = []
    for rec in records:
        rows = rec["rows"]
        for r in rows:
            if baseline is not None:
                controls = baseline[tuple(rec["graph"])]
                other = next(
                    x for x in controls if x["model"] == r["model"] and x["method"] == r["method"]
                )
            else:
                other = next(
                    x
                    for x in rows
                    if x["model"] == "M2"
                    and x["method"] == r["method"]
                    and x["label"] == r["label"]
                )
            a, b = r["stats"], other["stats"]
            ok = "position" in a and "position" in b
            diff = {
                k: a[k] - b[k]
                for k in ("position", "map", "heading", "success", "start", "confirmed_m")
                if ok and a.get(k) is not None and b.get(k) is not None
            }
            output.append(
                dict(
                    graph=rec["graph"],
                    model=r["model"],
                    method=r["method"],
                    label=r["label"],
                    reference=other["file"],
                    file=r["file"],
                    paired=ok,
                    stats=a,
                    control_reason=b["reason"],
                    delta=diff,
                )
            )
    return output


def contrasts(records):
    """Each direct M5 comparison uses its own common-success denominator."""
    output = []
    for rec in records:
        for target in rec["rows"]:
            if target["model"] != "M5":
                continue
            for control in rec["rows"]:
                if (
                    control["model"] == "M5"
                    or control["method"] != target["method"]
                    or control["label"] != target["label"]
                ):
                    continue
                a, b = target["stats"], control["stats"]
                ok = "position" in a and "position" in b
                output.append(
                    dict(
                        graph=rec["graph"],
                        method=target["method"],
                        label=target["label"],
                        control=control["model"],
                        paired=ok,
                        reasons=[a["reason"], b["reason"]],
                        delta={
                            k: a[k] - b[k]
                            for k in (
                                "position",
                                "map",
                                "heading",
                                "success",
                                "start",
                                "confirmed_m",
                            )
                            if ok and a.get(k) is not None and b.get(k) is not None
                        },
                    )
                )
    return output


def summarize(comparisons):
    grouped = {}
    for row in comparisons:
        group = (row["graph"][1], row["label"], row["model"], row["method"])
        grouped.setdefault(group, []).append(row)
    out = []
    for (case, label, model, method), rows in grouped.items():
        stats = [r["stats"] for r in rows]
        iterations = [s["iterations"] for s in stats if "iterations" in s]
        out.append(
            dict(
                case=case,
                label=label,
                model=model,
                method=method,
                total=len(rows),
                paired=sum(r["paired"] for r in rows),
                failed=sum("position" not in s for s in stats),
                limit=sum(s["reason"] == "limit" for s in stats),
                singular=sum(s["reason"] == "singular" for s in stats),
                scheduled=sum(s["scheduled"] for s in stats),
                missed=sum(s["failed"] for s in stats),
                iterations_p50_p90=np.percentile(iterations, [50, 90]).tolist()
                if iterations
                else None,
                median_ms=median(s["median_ms"] for s in stats),
            )
        )
    return out


def execute(root, stage):
    if any(
        os.environ.get(k) != "1"
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
    ):
        raise ValueError("use docker_run.sh bench with single-thread BLAS")
    if stage != "D1" and not (root / "manifest.json").is_file():
        raise ValueError("D1 manifest required")
    check_or_save(root / "manifest.json", version())
    chosen = None
    base = None
    if stage == "D2":
        base = {tuple(r["graph"]): r["rows"] for r in completed(root, "D1")}
    if stage == "D3":
        decision = choice(root)
        check_or_save(root / "selection.json", decision)
        chosen = decision["chosen"]
    if stage.startswith("V"):
        frozen = json.loads((root / "frozen.json").read_text())
        if frozen != freeze_record(root):
            raise ValueError("invalid freeze")
        chosen = frozen["selection"]["chosen"]
    records = [run_graph(root, stage, g, chosen) for g in partition(stage)]
    comparisons = paired(records, base)
    check_or_save(root / stage / "paired.json", comparisons)
    check_or_save(root / stage / "summary.json", summarize(comparisons))
    if base is None:
        check_or_save(root / stage / "m5_contrasts.json", contrasts(records))
    check_or_save(
        root / stage / "complete.json", {key(r["graph"]): digest(encode(r)) for r in records}
    )
    if stage == "D3":
        check_or_save(root / "frozen.json", freeze_record(root))


def freeze_record(root):
    decision = choice(root)
    if decision != json.loads((root / "selection.json").read_text()):
        raise ValueError("selection changed")
    completed(root, "D3")
    return dict(
        selection=decision,
        manifest=digest((root / "manifest.json").read_bytes()),
        seals={s: digest((root / s / "complete.json").read_bytes()) for s in ("D1", "D2", "D3")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES, nargs="?")
    parser.add_argument("--execute", type=Path, metavar="RUN_DIR")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.execute:
        if not args.stage or args.list:
            parser.error("execution requires one stage and no --list")
        execute(args.execute, args.stage)
    else:
        for stage in [args.stage] if args.stage else STAGES:
            group = partition(stage)
            print(stage, len(group))
            if args.list:
                for g in group:
                    print(key(g))


if __name__ == "__main__":
    main()
