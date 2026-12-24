"""Pair observations across methods. Audit labels stay outside Dataset."""

from dataclasses import dataclass, replace
from hashlib import sha256

import numpy as np

from .core import linearize
from .observations import View, generate, nominal
from .simulation import modes
from .swaps import exchange
from .trust_geometry import Geometry, scene
from .trust_plan import PLAN
from .types import Dataset


@dataclass
class Sample:
    raw: Dataset
    truth: tuple
    geometry: Geometry
    view: View
    audit: dict


def fingerprint(d):
    digest = sha256()
    for a in (d.time_s, d.odom, d.Q, d.pose, d.cone, d.obs, d.R):
        digest.update(str((a.shape, a.dtype)).encode())
        digest.update(a.tobytes())
    return digest.hexdigest()


def sample(name, case, seed):
    raw, t, g = scene(name, seed)
    return inject(raw, t, g, PLAN["scenarios"][case])


def inject(raw, t, g, params):
    noise = {k: params[k] for k in ("drop", "ar", "phi") if k in params}
    v, labels = generate(raw, modes[1], **noise)
    if v is None:
        raise ValueError("empty graph after dropout")
    d = v.data
    ids = g.original[v.landmarks]
    ranges = np.linalg.norm(d.obs, axis=1)
    far = np.flatnonzero(ranges >= 10)
    k = len(d.obs)
    audit = dict(
        K=k,
        F=len(far),
        rows=v.rows.tolist(),
        original=ids.tolist(),
        shift=labels["shift"].tolist(),
        changed=0,
    )
    if "swap" in params:
        b = params["frames"]
        minimum = params["minimum"]
        rate = params["swap"]
        rejected = {}
        data, events, candidates = exchange(
            d,
            ids,
            t[1][v.landmarks],
            rate,
            params.get("mode", "adjacent_same_side"),
            minimum,
            b,
            complete_only=True,
            eligible_only=True,
            adjacency=g.edges,
            rejected=rejected,
        )
        n = int(np.count_nonzero(ranges >= minimum))
        changed = 2 * len(events)
        if not np.array_equal(
            np.sort(d.pose * d.count + d.cone), np.sort(data.pose * d.count + data.cone)
        ):
            raise ValueError("swap changed frame membership")
        audit.update(
            events=events,
            changed=changed,
            candidates=candidates,
            eligible=n,
            actual=changed / n if n else None,
            overall=changed / k,
            target=rate,
            shortfall=int(rate * n / (2 * b)) - len(events) // b,
            rejected=rejected,
            exposure="empty" if not n else "none" if not events else "present",
        )
        d = data
    elif "offset" in params:
        rng = np.random.default_rng([d.seed, 612])
        rows = rng.choice(far, size=int(len(far) * params["offset"]), replace=False)
        offset = rng.choice([-1.0, 1.0], len(rows)) * rng.uniform(
            *params["amplitude"], size=len(rows)
        )
        obs = d.obs.copy()
        obs[rows, 0] += offset
        d = replace(d, obs=obs, R=nominal(obs, modes[1]))
        state = np.r_[t[0][1:].ravel(), t[1][v.landmarks].ravel()]
        r = linearize(d, state)[0][3 * len(d.odom) :].reshape(-1, 2)
        audit.update(
            offset_rows=rows.tolist(),
            offset=offset.tolist(),
            pre_range=ranges[rows].tolist(),
            whitened=np.linalg.norm(r[rows], axis=1).tolist(),
            changed=len(rows),
        )
    audit["measurements"] = {
        field: getattr(d, field).tolist()
        for field in ("time_s", "odom", "Q", "pose", "cone", "obs", "R")
    }
    audit["hash"] = fingerprint(d)
    return Sample(raw, t, g, replace(v, data=d), audit)
