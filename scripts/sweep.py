"""Serial paired E2–E4 runs. Each completed dataset is an atomic checkpoint."""

import gzip
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from fsae_graphslam.core import initialize, optimize, unpack
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.simulation import errors, modes, rms, simulate, variants

cfg = yaml.safe_load(Path("configs/sweep.yaml").read_text())


def evaluate(d, truth, x, design, ids, result):
    err = errors(d, x, truth)
    data = dict(
        rmse=[rms(v) for v in [err[0][1:], err[1][1:], err[2]]],
        position=err[0].tolist(),
        heading=err[1].tolist(),
        map_error=err[2].tolist(),
        path=unpack(d, x)[0].tolist(),
    )
    if result == "Odom":
        data["rmse"][2] = None
        del data["map_error"]
        return data
    assert len(ids) == len(set(ids)) and len(set(d.cone[ids])) == d.count
    H = design.matrix(ids).toarray()
    eig = np.linalg.eigvalsh(H)
    assert eig[0] > 0
    data.update(
        D=float(np.log(eig).sum()),
        A=float((1 / eig).sum()),
        E=float(eig[0]),
        largest=float(eig[-1]),
        condition=float(eig[-1] / eig[0]),
        variance=np.linalg.inv(H).diagonal().tolist(),
        counts=np.bincount(d.cone[ids]).tolist(),
    )
    return data


def measure(d, truth, design, method, b, seed):
    offline = method in ("SQP", "GA")
    timings = []
    first = None
    detail = {}
    for rep in range(1 if offline else cfg["repeats"]):
        rng = np.random.default_rng(seed)
        start = perf_counter()
        x = initialize(d)
        init = perf_counter()
        candidate = (
            LargeDesign(d, x if method in ("Greedy", "GA", "SQP") else None)
            if method not in ("Full", "Odom")
            else None
        )
        built = perf_counter()
        if method == "Odom":
            ids = []
        elif method == "Full":
            ids = list(range(len(d.obs)))
        elif method == "Greedy":
            ids = candidate.greedy(b)
        elif method == "GA":
            ids = candidate.genetic(b, rng)
        elif method == "SQP":
            ids, detail = candidate.bound(b)
        elif method == "Random":
            ids = candidate.baseline(b, rng, False)
        elif method == "Uniform":
            ids = candidate.uniform(b)
        else:
            raise ValueError(method)
        ids = list(ids)
        selected = perf_counter()
        if method == "Odom":
            info = dict(reason="integrated", iterations=0)
            y = x
        else:
            y, info = optimize(d, x, ids=ids)
        end = perf_counter()
        if rep:
            assert ids == first
        first = ids
        timings.append(
            [
                1000 * v
                for v in [init - start, built - init, selected - built, end - selected, end - start]
            ]
        )
    assert len(ids) == b
    ok = info["reason"] in ("gradient", "step", "integrated")
    return dict(
        method=method,
        b=b,
        ids=ids,
        ok=ok,
        solver=info,
        times=timings,
        relaxation=detail,
        **evaluate(d, truth, y, design, ids, method),
    )


def run(d, truth, scene, mode, meta, stage):
    design = LargeDesign(d, initialize(d))
    seed = d.seed + cfg["selection_seed_offset"]
    k = len(d.obs)
    output = dict(
        scene=scene,
        mode=mode,
        seed=d.seed,
        selection_seed=seed,
        K=k,
        L=d.count,
        pose=d.pose.tolist(),
        cone=d.cone.tolist(),
        truth=truth[0].tolist(),
        landmarks=truth[1].tolist(),
        ranges=np.linalg.norm(d.obs, axis=1).tolist(),
        angles=np.arctan2(d.obs[:, 1], d.obs[:, 0]).tolist(),
        meta=meta,
        results=[],
    )
    results = output["results"]
    for method, b in [("Odom", 0), ("Full", k)]:
        results.append(measure(d, truth, design, method, b, seed))
    for b, methods in schedule(stage, d):
        group = [measure(d, truth, design, method, b, seed) for method in methods]
        if "SQP" in methods:
            upper = group[methods.index("SQP")]["relaxation"]["upper"]
            for row in group:
                assert row["D"] <= upper + 1e-6
                row["upper_gap"] = upper - row["D"]
        for row in group:
            if b == k:
                assert abs(row["D"] - results[1]["D"]) < 1e-6
        results.extend(group)
    return output


def schedule(stage, d):
    if stage == "e4":
        for b in cfg["e4_budgets"]:
            yield b, ["Greedy", "Uniform", "Random"]
        return
    if stage == "e3":
        for b in cfg["e3_budgets"]:
            methods = ["Greedy", "Random", "Uniform"]
            if b == cfg["e3_kkt_budget"]:
                methods.append("SQP")
            yield b, methods
        return
    if stage != "e2":
        raise ValueError(stage)
    for rho in cfg["rho"]:
        b = d.count + int(rho * (len(d.obs) - d.count))
        methods = ["Greedy", "Uniform", "Random", "SQP"]
        if rho in cfg["ga_rho"]:
            methods.append("GA")
        yield b, methods


def datasets(stage):
    if stage == "e4":
        from fsae_graphslam.elements import elements, layout, observe

        for spec in elements:
            for sign in (1, -1):
                geometry = layout(spec, sign, cfg)
                for seed in cfg["seeds"]:
                    d, truth, meta = observe(geometry, seed)
                    yield d, truth, meta["name"], "BEV", meta
        return
    if stage == "e3":
        for v in variants:
            for seed in cfg["seeds"]:
                for mode, label in zip(modes, ["constant", "BEV"], strict=True):
                    d, truth = simulate(v, mode, seed)
                    yield (
                        d,
                        truth,
                        v["id"],
                        label,
                        dict(
                            generated=18 if v["id"] == "T1-S0-6m" else 30,
                            curvature=v["curvature_inv_m"],
                        ),
                    )
        return
    for v in [variants[0], variants[3]]:
        for seed in cfg["seeds"]:
            d, truth = simulate(v, modes[1], seed)
            yield d, truth, v["id"], "BEV", dict(generated=30)


def main(stage, folder):
    folder.mkdir(parents=True, exist_ok=True)
    warm = True
    for d, truth, scene, mode, meta in datasets(stage):
        path = folder / f"{scene}-{mode}-{d.seed}.json.gz"
        if path.exists():
            continue
        if warm:
            design = LargeDesign(d, initialize(d))
            for method in ["Greedy", "Random", "Uniform", "Full", "Odom", "SQP", "GA"]:
                measure(
                    d,
                    truth,
                    design,
                    method,
                    len(d.obs) if method == "Full" else 0 if method == "Odom" else d.count + 3,
                    999,
                )
            warm = False
        data = run(d, truth, scene, mode, meta, stage)
        tmp = path.with_suffix(".tmp")
        with gzip.open(tmp, "wt") as file:
            json.dump(data, file, allow_nan=False)
        tmp.replace(path)
        print(path.name, len(data["results"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
