"""Locked E6.5 evaluation. One job per scene, seed, disturbance and gate."""

import sys
from dataclasses import replace
from pathlib import Path

from e6 import C, execute, inject, jobs, panel
from e63 import choose, compare

from fsae_graphslam.far_design import FarDesign

F = C["frozen"]


def selector(d, x, b, name, params):
    if name == "v2":
        m = FarDesign(d, x, **params)
        return m.greedy(b), None
    return choose(d, x, b, name, params)


def methods():
    yield "Full", 100, {}
    design = C["design"]
    for r in C["rates"]:
        if r < 100:
            yield "Uniform", r, {}
            yield "Strat", r, {k: design[k] for k in ("far", "quota", "gap")}
            yield "v2", r, dict(far=design["far"], quota=design["quota"], penalty=F["penalty"])


def job(args):
    i, seed, case, kind = args
    params = F["cases"][case]
    data = panel(i, seed, params.get("noise"))
    raw, t, geo, v = data
    rate = params.get("rate", 0)
    d, events, n = inject(
        data,
        rate,
        params.get("mode", "adjacent_same_side"),
        params.get("minimum", 0),
        params.get("burst", 1),
    )
    key = dict(scene=C["scenes"][i], seed=seed, case=case)
    result = compare(
        (raw, t, geo, replace(v, data=d)),
        key,
        kind,
        C["gate"] | F["gates"][kind],
        list(methods()),
        selector,
    )
    result["events"] = []
    result["exposure"] = []
    if kind == "none":
        result["exposure"].append(
            dict(
                **key,
                K=len(d.obs),
                eligible=n,
                rate=rate,
                pairs=len(events),
                actual=2 * len(events) / len(d.obs),
                short=int(rate * len(d.obs) / 2) - len(events),
            )
        )
        result["events"].extend(
            dict(**key, start=start, frame=f, a=a, b=b, j=j, h=h, size=size, stop=why)
            for start, f, a, b, j, h, size, why in events
        )
    return result


if __name__ == "__main__":
    assert set(C["dev"]).isdisjoint(C["validation"])
    tasks = [(i, s, c, g) for i, s in jobs(C["validation"]) for c in F["cases"] for g in F["gates"]]
    execute(Path(sys.argv[1]), job, tasks, workers=14)
