"""Original E5 closed loop, shared with P1 Trust."""

import numpy as np

from .core import wrap
from .elements import simple
from .simulation import settings

spec = settings["tracks"]["tier3_holdout_track"]


def track():
    # 14 + 36 + 14 + 46 + 10 metres. Two equal half-turns close exactly.
    ds = 0.02
    length = spec["target_lap_length_m"]
    s = np.linspace(0, length, round(length / ds) + 1)
    u = (s[:-1] + ds / 2) % 120
    k = np.zeros_like(u)
    ch = (u >= 14) & (u < 50)
    k[ch] = 0.056 * np.cos(2 * np.pi * (u[ch] - 14) / 36)
    turn = (u >= 64) & (u < 110)
    k[turn] = np.pi / 46 * (0.35 + 1.3 * (u[turn] - 64) / 46)
    yaw = np.r_[0, np.cumsum(k * ds)]
    mid = (yaw[1:] + yaw[:-1]) / 2
    xy = np.vstack(([0.0, 0.0], np.cumsum(ds * np.c_[np.cos(mid), np.sin(mid)], axis=0)))
    assert np.linalg.norm(xy[-1]) < 1e-8 and abs(yaw[-1] - 2 * np.pi) < 1e-8
    assert 1 / np.abs(k).max() >= spec["min_centerline_radius_m"]
    normal = np.c_[-np.sin(yaw), np.cos(yaw)]
    for lateral in (-1.75, 0, 1.75):
        assert simple((xy + lateral * normal)[:-1], closed=True)
    station = np.arange(0, length, spec["cone_spacing_m"])
    index = np.rint(station / ds).astype(int)
    widths = np.where(station == 0, 0.285, 0.228)
    cones = (
        xy[index, None, :]
        + normal[index, None, :]
        * np.array([1, -1])[None, :, None]
        * ((3.5 + widths) / 2)[:, None, None]
    ).reshape(-1, 2)
    profile = spec["speed_profiles"]["curvature_limited"]
    speed = np.minimum(
        profile["max_straight_speed_mps"],
        np.sqrt(profile["max_lateral_accel_mps2"] / np.maximum(abs(k), 1e-9)),
    )
    for j in range(len(speed) - 2, -1, -1):
        speed[j] = min(speed[j], np.sqrt(speed[j + 1] ** 2 + 8 * ds))
    for j in range(1, len(speed)):
        speed[j] = min(speed[j], np.sqrt(speed[j - 1] ** 2 + 6 * ds))
    assert min(speed) >= profile["min_speed_mps"]
    stage = spec["include_staging_straight_m"]
    clock = np.r_[0, stage / speed[0], stage / speed[0] + np.cumsum(ds / speed)]
    ticks = np.arange(0, clock[-1], 1 / spec["pose_rate_hz"])
    ticks = np.r_[ticks, clock[-1]]
    travel = np.interp(ticks, clock, np.r_[-stage, s])
    poses = np.column_stack(
        [
            np.interp(travel, np.r_[-stage, s], np.r_[initial, values])
            for initial, values in [(-stage, xy[:, 0]), (0, xy[:, 1]), (0, yaw)]
        ]
    )
    poses[:, 0] += stage
    poses[:, 2] = wrap(poses[:, 2])
    cones[:, 0] += stage
    return ticks, poses, cones, travel
