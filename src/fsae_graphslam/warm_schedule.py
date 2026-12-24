"""One pinned process per model, all time steps stay in the same process."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .trust import MODELS


def pin(cpu):
    if cpu not in os.sched_getaffinity(0):
        raise RuntimeError("CPU outside allowed set")
    os.sched_setaffinity(0, {cpu})
    if os.sched_getaffinity(0) != {cpu}:
        raise RuntimeError("affinity not applied")


def worker(fn, model, cpu, args):
    pin(cpu)
    return fn(model, *args)


def dispatch(fn, *args):
    cpus = range(1, len(MODELS) + 1)
    siblings = [
        Path(f"/sys/devices/system/cpu/cpu{i}/topology/thread_siblings_list").read_text()
        for i in cpus
    ]
    if len(set(siblings)) != len(MODELS) or not set(cpus) <= os.sched_getaffinity(0):
        raise RuntimeError("seven independent cores unavailable")
    # Dedicated executors prevent a fast model from reusing another model's pinned worker.
    from contextlib import ExitStack

    with ExitStack() as stack:
        tasks = [
            stack.enter_context(
                ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context("spawn"))
            ).submit(worker, fn, m, cpu, args)
            for m, cpu in zip(MODELS, cpus, strict=True)
        ]
        return [t.result() for t in tasks]
