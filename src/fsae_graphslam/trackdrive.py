"""Independent 490 m loop. Only the simulator and evaluator see physical IDs."""

from functools import lru_cache

import numpy as np

from .core import wrap
from .elements import simple
from .loop import spec
from .simulation import measurements, modes
from .trust_data import inject
from .trust_geometry import Geometry, physical_ids
from .trust_plan import PLAN

NAME = "T4-Trackdrive-Holdout-2027"
LENGTH = 490.0


@lru_cache(None)
def course():
    # Two half-turns. Both contain a separated right/left hairpin pair.
    arcs = [
        (26, 0),
        (32, "chicane"),
        (12, 0),
        (6 * np.pi, -1 / 6),
        (24, 0),
        (6 * np.pi, 1 / 6),
        (40, 0),
        (65, "decreasing"),
        (245 - 70 - 12 * np.pi - 24 - 40 - 65, 0),
    ]
    widths = []
    curves = []
    for length, kind in arcs:
        n = int(np.ceil(length / 0.02))
        u = (np.arange(n) + 0.5) / n
        if kind == "chicane":
            k = 0.067 * np.cos(2 * np.pi * u)
        elif kind == "decreasing":
            k = np.pi / length * (0.5 + u)
        else:
            k = np.full(n, kind)
        widths.append(np.full(n, length / n))
        curves.append(k)
    ds = np.tile(np.concatenate(widths), 2)
    k = np.tile(np.concatenate(curves), 2)
    s = np.r_[0, np.cumsum(ds)]
    yaw = np.r_[0, np.cumsum(k * ds)]
    mid = (yaw[1:] + yaw[:-1]) / 2
    xy = np.vstack(([0.0, 0.0], np.cumsum(ds[:, None] * np.c_[np.cos(mid), np.sin(mid)], axis=0)))
    normal = np.c_[-np.sin(yaw), np.cos(yaw)]
    assert np.linalg.norm(xy[-1]) < 1e-7 and abs(yaw[-1] - 2 * np.pi) < 1e-8
    assert 1 / abs(k).max() >= 4.5 and abs(s[-1] - LENGTH) < 1e-7
    for edge in [-1.9, 0, 1.9]:
        assert simple((xy + normal * edge)[:-1], closed=True)
    stations = np.arange(0, LENGTH, spec["cone_spacing_m"])
    i = np.searchsorted(s, stations)
    width = (3.5 + np.where(stations == 0, 0.285, 0.228)) / 2
    cones = (
        xy[i, None, :]
        + normal[i, None, :] * np.array([1, -1])[None, :, None] * width[:, None, None]
    ).reshape(-1, 2)
    profile = spec["speed_profiles"]["curvature_limited"]
    v = np.minimum(
        profile["max_straight_speed_mps"],
        np.sqrt(profile["max_lateral_accel_mps2"] / np.maximum(abs(k), 1e-10)),
    )
    for j in range(len(v) - 2, -1, -1):
        v[j] = min(v[j], np.sqrt(v[j + 1] ** 2 + 8 * ds[j]))
    for j in range(1, len(v)):
        v[j] = min(v[j], np.sqrt(v[j - 1] ** 2 + 6 * ds[j - 1]))
    assert v.min() >= profile["min_speed_mps"] and abs(v[0] - v[-1]) < 1e-10
    stage = spec["include_staging_straight_m"]
    xy[:, 0] += stage
    cones[:, 0] += stage
    return s, xy, yaw, cones, np.r_[0, np.cumsum(ds / v)], v


def lap(scene, seed, number=1, noise=True):
    s, xy, yaw, cones, clock, v = course()
    approach = spec["include_staging_straight_m"] if number == 1 else 0
    elapsed = clock[-1] + approach / v[0]
    times = np.r_[np.arange(0, elapsed, 1 / spec["pose_rate_hz"]), elapsed]
    t = times - approach / v[0]
    travel = np.where(t < 0, t * v[0], np.interp(t, clock, s))
    p = np.column_stack([np.interp(travel, s, x) for x in (xy[:, 0], xy[:, 1], yaw)])
    p[:, 0] += np.minimum(travel, 0)
    p[:, 2] = wrap(p[:, 2])
    key = seed if number == 1 else seed * 100 + number
    raw, truth = measurements(
        NAME, modes[1], key, noise, times, p, cones, np.diff(travel), np.diff(times)
    )
    ids = physical_ids(cones, truth[1])
    orange = ids < 2
    allowed = set(ids[~orange].tolist())
    g = Geometry(
        travel,
        np.where(travel < 0, "staging", "lap"),
        ids,
        1 - 2 * (ids % 2),
        {(a, a + 2) for a in allowed if a + 2 in allowed},
        orange,
    )
    return inject(raw, truth, g, PLAN["scenarios"][scene])
