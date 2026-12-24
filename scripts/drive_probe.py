"""Development seed only. Verify deterministic parallel handoff before T4 validation."""

import os
import resource
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
from drive_run import JOBS, ROOT, course, lap, localize, prefix, run, stream, unpack


def probe(index):
    name, model, method, params = JOBS[index]
    s = lap("clean", 501)
    view = prefix(s.view, len(s.view.data.time_s))
    t = perf_counter()
    x, info = run.fit(view.data, model, method, params)
    elapsed = perf_counter() - t
    assert x is not None
    p, m = unpack(view.data, x)
    m.flags.writeable = False
    _, first = np.unique(view.data.cone, return_index=True)
    colors = np.where(s.geometry.orange, 0, s.geometry.side)[s.raw.cone[view.rows[first]]]
    second = lap("burst", 501, 2)
    a, faults = stream(second)
    t = perf_counter()
    rows = localize(a, m, colors, p[-1], model, params, faults)
    loc = perf_counter() - t
    assert sum(r[6] for r in rows) > 0
    return dict(
        model=name,
        hash=run.digest(x.tobytes() + run.encode(rows)),
        map_seconds=elapsed,
        loc_seconds=loc,
        peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        frames=len(p),
        landmarks=len(m),
        updates=len(rows),
        reason=info["reason"],
    )


if __name__ == "__main__":
    s, xy, yaw, cones, clock, v = course()
    cpus = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, {min(cpus)})
        serial = list(map(probe, range(3)))
    finally:
        os.sched_setaffinity(0, cpus)
    with ProcessPoolExecutor(3) as pool:
        parallel = list(pool.map(probe, range(3)))
    assert [x["hash"] for x in serial] == [x["hash"] for x in parallel]
    result = dict(
        serial=serial, parallel=parallel, lap_seconds=clock[-1], length=s[-1], min_speed=min(v)
    )
    print(result)
    run.save(ROOT / "probe.json", result)
