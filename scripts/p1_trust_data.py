"""Audit whole swap events using the historical E6 development fixture only."""

import json

import numpy as np
from e6 import C, panel
from p1_trust_step0 import PARAMS

from fsae_graphslam.core import initialize
from fsae_graphslam.swaps import exchange
from fsae_graphslam.trust import optimize_trust


def audit(i, scenario):
    rate, minimum, length, mode = {
        "isolated": (0.05, 10, 1, "adjacent_same_side"),
        "burst": (0.10, 10, 3, "adjacent_same_side"),
        "nearest": (0.10, 0, 3, "nearest_other"),
        "mixed": (0.05, 10, 3, "adjacent_same_side"),
    }[scenario]
    params = dict(drop=0.3, ar=0.18, phi=0.9) if scenario == "mixed" else {}
    _, truth, geo, view = panel(i, 501, params)
    d = view.data
    args = (d, geo[1][view.landmarks], truth[1][view.landmarks], rate, mode, minimum, length)
    sample, events, candidates = exchange(*args, complete_only=True)
    assert events == exchange(*args, complete_only=True)[1]
    assert np.array_equal(
        np.sort(d.pose * d.count + d.cone), np.sort(sample.pose * d.count + sample.cone)
    )
    assert len(events) * 2 == np.count_nonzero(d.cone != sample.cone) <= rate * len(d.obs)
    assert events and len(events) % length == 0
    used = {(f, j, h) for _, f, _, _, j, h, _, _ in events}
    for k in range(0, len(events), length):
        start, _, _, _, j, h, _, _ = events[k]
        assert (start - 1, j, h) not in used and (start + length, j, h) not in used
        for offset, row in enumerate(events[k : k + length]):
            a, b = row[2:4]
            assert row == (start, start + offset, a, b, j, h, length, "complete")
            assert min(np.linalg.norm(d.obs[[a, b]], axis=1)) >= minimum
    record = dict(
        scene=C["scenes"][i],
        scenario=scenario,
        seed=d.seed,
        K=len(d.obs),
        candidates=candidates,
        target=rate,
        actual=2 * len(events) / len(d.obs),
        changed=2 * len(events),
        events=np.asarray(events, dtype=object).tolist(),
    )
    if scenario == "burst":
        x0 = initialize(sample, "median")
        _, info = optimize_trust(sample, x0, "M5", PARAMS)
        record.update(
            dimension=len(x0),
            reason=info["reason"],
            iterations=info["iterations"],
            rejected=info["rejected"],
        )
    return record


if __name__ == "__main__":
    for i in range(len(C["scenes"])):
        for scenario in ("isolated", "burst", "nearest", "mixed"):
            print(json.dumps(audit(i, scenario), default=int))
