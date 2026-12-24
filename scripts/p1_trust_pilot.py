"""Single historical seed, fixed example parameters, no model selection."""

import json
from dataclasses import replace

import numpy as np
from bridge import metrics
from e6 import C, panel
from p1_trust_step0 import PARAMS

from fsae_graphslam.core import initialize, linearize
from fsae_graphslam.observations import nominal
from fsae_graphslam.simulation import modes
from fsae_graphslam.swaps import exchange
from fsae_graphslam.trust import MODELS, optimize_trust

SWAPS = {
    "isolated": (0.15, 10, 1),
    "burst": (0.30, 10, 3),
    "nearest": (0.10, 0, 3),
    "mixed": (0.15, 10, 3),
}
SCENARIOS = ("clean", "isolated", "burst", "nearest", "far_outlier", "dropout", "drift", "mixed")


def sample(i, scenario, seed):
    if scenario not in SCENARIOS:
        raise ValueError(scenario)
    params = dict(
        drop=0.3 if scenario in ("dropout", "mixed") else 0,
        ar=0.18 if scenario in ("drift", "mixed") else 0,
        phi=0.9,
    )
    _, truth, geo, view = panel(i, seed, params)
    d = view.data
    t = truth[0], truth[1][view.landmarks]
    ranges = np.linalg.norm(d.obs, axis=1)
    audit = dict(scene=C["scenes"][i], scenario=scenario, seed=seed, K=len(ranges))
    if scenario in SWAPS:
        rate, minimum, length = SWAPS[scenario]
        mode = "nearest_other" if scenario == "nearest" else "adjacent_same_side"
        n = int(np.count_nonzero(ranges >= minimum))
        new, events, candidates = exchange(
            d,
            geo[1][view.landmarks],
            t[1],
            rate,
            mode,
            minimum,
            length,
            complete_only=True,
            eligible_only=True,
        )
        changed = int(np.count_nonzero(new.cone != d.cone))
        assert changed == 2 * len(events) <= rate * n
        assert all(e[6:] == (length, "complete") for e in events)
        audit.update(
            eligible=n,
            candidates=candidates,
            target=rate,
            changed=changed,
            actual=changed / n if n else None,
            overall=changed / len(ranges),
            events=events,
        )
        d = new
    elif scenario == "far_outlier":
        rng = np.random.default_rng([seed, 612])
        far = np.flatnonzero(ranges >= 10)
        rows = rng.choice(far, size=len(far) // 10, replace=False)
        offset = rng.choice([-1.0, 1.0], len(rows)) * rng.uniform(0.6, 0.8, len(rows))
        obs = d.obs.copy()
        obs[rows, 0] += offset
        d = replace(d, obs=obs, R=nominal(obs, modes[1]))
        # Truth is used only for the generator audit, never forwarded to the solver.
        state = np.r_[t[0][1:].ravel(), t[1].ravel()]
        residual = linearize(d, state)[0][3 * len(d.odom) :].reshape(-1, 2)
        audit.update(
            eligible=len(far),
            rows=rows.tolist(),
            offset=offset.tolist(),
            pre_range=ranges[rows].tolist(),
            whitened=np.linalg.norm(residual[rows], axis=1).tolist(),
        )
    return d, t, audit


def main():
    for i in range(len(C["scenes"])):
        for scenario in SCENARIOS:
            d, t, audit = sample(i, scenario, 501)
            print(json.dumps(audit, default=int), flush=True)
            x0 = initialize(d, "median")
            for model in MODELS:
                for method in ("GN", "LM"):
                    x, info = optimize_trust(d, x0, model, PARAMS, method)
                    row = dict(
                        scene=C["scenes"][i],
                        scenario=scenario,
                        seed=d.seed,
                        model=model,
                        method=method,
                        reason=info["reason"],
                        iterations=info["iterations"],
                        rejected=info["rejected"],
                    )
                    if info["reason"] in ("gradient", "step"):
                        row.update(metrics(d, t, x))
                    print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
