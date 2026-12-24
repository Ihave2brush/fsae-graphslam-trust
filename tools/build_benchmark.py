"""Rebuild paired summaries from sealed CSVs, without running any solver."""

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/benchmarks"
MODELS = ("M1", "M2", "M5-CAL")
SOLVERS = ("GN", "LM", "SLSQP")


def read(name, manifest):
    path = f"results/inputs/{name}.csv"
    data = (ROOT / path).read_bytes()
    if hashlib.sha256(data).hexdigest() != manifest["inputs"][path]["sha256"]:
        raise ValueError(f"Checksum mismatch: {path}")
    return list(csv.DictReader(io.StringIO(data.decode())))


def paired(rows, names, n, field="model"):
    groups = defaultdict(dict)
    for row in rows:
        key = (row["track"], row["scene"], row["seed"], row.get("frames"))
        label = row[field]
        if label in groups[key]:
            raise ValueError(f"Duplicate {label} in {key}")
        groups[key][label] = row
    if len(groups) != n or any(set(g) != set(names) for g in groups.values()):
        raise ValueError(f"Expected {n} complete groups of {names}")
    return list(groups.values())


def common(groups):
    return [g for g in groups if all(r["reason"] == "step" for r in g.values())]


def avg(groups, model, column="map_cm"):
    return mean(float(g[model][column]) for g in groups)


def timing(groups, name):
    return median(float(g[name]["ms"]) for g in groups)


def tables():
    manifest = json.loads((ROOT / "results/manifests/source.json").read_text())
    rows = read("main", manifest)
    result = defaultdict(list)
    for method in ("GN", "LM"):
        groups = paired(
            (r for r in rows if r["method"] == method and r["model"] in MODELS), MODELS, 1000
        )
        matched = common(groups)
        for model in MODELS:
            count = sum(g[model]["reason"] == "step" for g in groups)
            result["convergence"].append(
                dict(
                    method=method,
                    model=model,
                    total=len(groups),
                    converged=count,
                    common=len(matched),
                )
            )
            if method == "GN":
                result["model_comparison"].append(
                    dict(
                        model=model,
                        n=len(matched),
                        map_cm=avg(matched, model),
                        pos_cm=avg(matched, model, "pos_cm"),
                    )
                )
        if method == "GN":
            for scene in sorted({g["M1"]["scene"] for g in groups}):
                part = [g for g in matched if g["M1"]["scene"] == scene]
                baseline = avg(part, "M2")
                proposed = avg(part, "M5-CAL")
                result["scenario_comparison"].append(
                    dict(
                        scene=scene,
                        n=len(part),
                        standard_cm=avg(part, "M1"),
                        huber_cm=baseline,
                        proposed_cm=proposed,
                        reduction_pct=100 * (baseline - proposed) / baseline,
                    )
                )

    short = paired(read("solver", manifest), SOLVERS, 54, "solver")
    stable = [g for g in short if all(r["valid"] == "True" for r in g.values())]
    for solver in SOLVERS:
        result["solver_comparison"].append(
            dict(
                solver=solver,
                total=len(short),
                converged=sum(g[solver]["success"] == "True" for g in short),
                common=len(stable),
                median_ms=timing(stable, solver),
                median_I_per_s=median(float(g[solver]["I_per_s"]) for g in stable),
            )
        )

    circuit = paired(read("circuit", manifest), MODELS, 40)
    matched = common(circuit)
    for model in MODELS:
        result["full_circuit"].append(
            dict(
                model=model,
                total=len(circuit),
                converged=sum(g[model]["reason"] == "step" for g in circuit),
                common=len(matched),
                common_map_cm=avg(matched, model),
                common_median_ms=timing(matched, model),
                all_map_cm=avg(circuit, model),
            )
        )
    return result


def build(check=False):
    for name, rows in tables().items():
        path = OUT / (name + ".csv")
        buf = io.StringIO()
        writer = csv.DictWriter(buf, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: f"{v:.8f}" if isinstance(v, float) else v for k, v in row.items()})
        data = buf.getvalue().encode()
        if check:
            if path.read_bytes() != data:
                raise ValueError(f"Outdated summary: {path}")
        else:
            OUT.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    build(parser.parse_args().check)
