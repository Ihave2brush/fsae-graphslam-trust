"""E6 runner utilities. The evaluator owns labels, geometry and reference states."""

import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import pandas as pd
import yaml
from bridge import metrics, scene
from timeline import geometry

from fsae_graphslam.core import initialize, optimize
from fsae_graphslam.observations import generate
from fsae_graphslam.simulation import modes
from fsae_graphslam.swaps import exchange

config = Path("configs/v2_sandbox.yaml")
C = yaml.safe_load(config.read_text())
good = ("step", "gradient")


def panel(i, seed, params=None):
    raw, t, meta = scene(i, seed)
    geo = geometry(raw, t, meta, i)
    v, _ = generate(raw, modes[1], **(params or {}))
    return raw, t, geo, v


def solve(d, t, ids, h):
    tic = perf_counter()
    x = initialize(d, "median")
    init = perf_counter() - tic
    tic = perf_counter()
    y, info = optimize(d, x, ids=ids, huber=h or None, max_iter=240)
    return dict(
        huber=h,
        init_s=init,
        solve_s=perf_counter() - tic,
        steps=info["iterations"],
        reason=info["reason"],
        **(metrics(d, t, y) if info["reason"] in good else {}),
    )


def inject(panel_data, rate, mode, minimum, burst, onset=False):
    raw, t, geo, v = panel_data
    return exchange(
        v.data, geo[1][v.landmarks], t[1][v.landmarks], rate, mode, minimum, burst, onset=onset
    )


def jobs(seeds):
    return list(product(range(len(C["scenes"])), seeds))


def execute(path, worker, tasks, workers=10):
    path.mkdir(parents=True, exist_ok=False)
    copyfile(config, path / config.name)
    with ProcessPoolExecutor(workers) as pool:
        batches = list(pool.map(worker, tasks))
    tables = {}
    for key in batches[0]:
        df = pd.DataFrame([row for batch in batches for row in batch[key]])
        df.to_csv(path / (key + ".csv.gz"), index=False)
        print(key, len(df), flush=True)
        if "reason" in df:
            print(df.reason.value_counts())
        tables[key] = df
    return tables


def sensitivity(args):
    i, seed = args
    data = panel(i, seed)
    _, t, _, v = data
    rows = []
    audit = []
    for mode, minimum, burst, rate in product(
        C["modes"], C["min_ranges"], C["bursts"], C["swap_rates"]
    ):
        d, events, n = inject(data, rate, mode, minimum, burst)
        k = len(d.obs)
        assert np.array_equal(d.cone, inject(data, rate, mode, minimum, burst)[0].cone)
        assert np.array_equal(
            np.sort(d.pose * d.count + d.cone), np.sort(v.data.pose * d.count + v.data.cone)
        )
        assert all(np.array_equal(getattr(d, x), getattr(v.data, x)) for x in ("pose", "obs", "R"))
        if not rate:
            assert np.array_equal(d.cone, v.data.cone)
        key = dict(
            scene=C["scenes"][i], seed=seed, mode=mode, minimum=minimum, burst=burst, rate=rate
        )
        for start, f, a, b, j, h, size, why in events:
            audit.append(dict(**key, start=start, frame=f, a=a, b=b, j=j, h=h, size=size, stop=why))
        for loss in (0, C["huber"]):
            rows.append(
                dict(
                    **key,
                    K=k,
                    eligible=n,
                    target=int(rate * k / 2),
                    pairs=len(events),
                    short=int(rate * k / 2) - len(events),
                    actual=2 * len(events) / k,
                    **solve(d, (t[0], t[1][v.landmarks]), np.arange(k), loss),
                )
            )
    return dict(raw=rows, events=audit)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    data = execute(path, sensitivity, jobs(C["dev"]))["raw"]
    data.groupby(["mode", "minimum", "burst", "rate", "huber"]).agg(
        n=("seed", "size"),
        success=("position", "count"),
        actual=("actual", "mean"),
        position=("position", "mean"),
        heading=("heading", "mean"),
        map=("map", "mean"),
    ).to_csv(path / "summary.csv")
