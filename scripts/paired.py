"""Budget curves with one-factor contrasts on a shared observation graph."""

import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from bridge import scene
from diagnose import cfg
from phases import run, solve

from fsae_graphslam.core import initialize
from fsae_graphslam.large import LargeDesign
from fsae_graphslam.observations import generate
from fsae_graphslam.reliable import Reliable, risk
from fsae_graphslam.simulation import modes


def choices(m, b):
    return dict(
        Random=lambda: m.baseline(b, np.random.default_rng([m.d.seed, b, 733]), False),
        Uniform=lambda: m.uniform(b),
        D=lambda: LargeDesign.greedy(m, b),
        spread=lambda: m.consistency(b, spread=True),
        joint=lambda: m.greedy(b),
    )


def sweep(args):
    i, seed, case, params, formal = args
    raw, t, _ = scene(i, seed)
    v, labels = generate(raw, modes[1], **params)
    d = v.data
    truth = t[0], t[1][v.landmarks]
    x = initialize(d, "median")
    tic = perf_counter()
    stats = risk(d, **cfg["risk"])
    a = stats["risk"]
    m = Reliable(d, x, a)
    setup = perf_counter() - tic
    near = labels["bad"][v.rows] & (np.linalg.norm(d.obs, axis=1) <= 12)
    rows = []
    counts = np.bincount(d.cone)
    for rate in ([0, 10, 30] if formal else []) + [50, 70, 80, 90, 95, 100]:
        b = m.k * rate // 100 if rate else d.count
        key = dict(
            scene=cfg["scenes"][i],
            case=case,
            seed=seed,
            rate=rate,
            K=m.k,
            L=d.count,
            b=b,
            lost=raw.count - d.count,
            single=(counts == 1).mean(),
            repeat=(counts > 1).mean(),
            single_risk=sum((counts[d.cone] == 1) & (a >= 0.5)),
            setup_s=setup,
        )
        if b < d.count:
            rows.append(dict(**key, reason="budget"))
            continue
        methods = choices(m, b) if rate < 100 else {"Full": lambda: list(range(m.k))}
        if (formal and rate < 100) or rate == 50:

            def variant(far, penalty, unknown=0.5, quality=True, budget=b):
                def select():
                    r = a if unknown == 0.5 else risk(d, unknown=unknown)["risk"]
                    alt = Reliable(d, x, r, far, penalty)
                    if not quality:
                        alt.w = np.clip((d.obs[:, 0] - 1.5) / 18.5, 0, 1)
                    return alt.greedy(budget)

                return select

            methods.update(
                zero=variant(0, 0),
                risk=variant(0, 0.1),
                far=variant(0.1, 0),
                unweighted=variant(0.1, 0.1, quality=False),
            )
            if not formal:
                methods.update(
                    risk5=variant(0.1, 0.5),
                    far5=variant(0.5, 0.1),
                    unknown0=variant(0.1, 0.1, 0),
                    unknown25=variant(0.1, 0.1, 0.25),
                )
        for label, choose in methods.items():
            tic = perf_counter()
            ids = list(choose())
            elapsed = perf_counter() - tic
            assert len(set(ids)) == b and np.unique(d.cone[ids]).size == d.count
            c = np.zeros(d.count)
            np.maximum.at(c, d.cone[ids], m.w[ids])
            hs = [0, 2]
            if not formal and label in ("joint", "Full") and rate in (50, 100):
                hs.extend([1, 3])
            for h in hs:
                rows.append(
                    dict(
                        **key,
                        method=label,
                        select_s=elapsed,
                        near_bad=int(near.sum()),
                        near_kept=int(near[ids].sum()),
                        mean_risk=a[ids].mean(),
                        deficit=m.deficit(c).mean(),
                        **solve(d, truth, x, ids, h),
                    )
                )
    return rows


if __name__ == "__main__":
    jobs = [
        (i, s, c, p, False) for i in range(3) for s in cfg["seeds"] for c, p in cfg["cases"].items()
    ]
    run(Path(sys.argv[1]), jobs, sweep)
