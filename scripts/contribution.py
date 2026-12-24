"""Replicate the original leave-one-out design across disjoint seed panels."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from diagnose import cfg, contributions


def worker(args):
    path, i, s, c = args
    contributions(path, i, s, {c: cfg["cases"][c]})


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(parents=True, exist_ok=False)
    jobs = []
    seeds = {"dev": cfg["seeds"], "validation": [307, 311, 313]}[sys.argv[2]]
    for i, name in enumerate(cfg["scenes"]):
        for seed in seeds:
            out = root / f"{name}-{seed}"
            out.mkdir()
            jobs.extend((out, i, seed, c) for c in cfg["cases"])
    with ProcessPoolExecutor(14) as pool:
        list(pool.map(worker, jobs))
