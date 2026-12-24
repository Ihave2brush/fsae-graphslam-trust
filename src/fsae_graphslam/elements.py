"""Tier 2 open road elements. Keep unwrapped headings for arc-length integration."""

import math

import numpy as np
from scipy.spatial import cKDTree

from .core import wrap
from .simulation import measurements, modes, settings

elements = settings["tracks"]["tier2_canonical_elements"]


def segments(c):
    if "entry_exit_straight_m" in c:
        length = c["entry_exit_straight_m"]
        r = c["centerline_radius_m"]
        return [
            (length, 0, 0),
            (math.radians(c["turn_angle_deg"]) * r, 1 / r, 1 / r),
            (length, 0, 0),
        ]
    parts = [(c["entry_straight_m"], 0, 0)]
    if "curvature_profile" in c:
        parts.append((c["arc_length_m"], c["curvature_start_inv_m"], c["curvature_end_inv_m"]))
        return parts
    if "arcs" in c:
        for arc in c["arcs"]:
            r = arc["radius_m"]
            theta = math.radians(arc["signed_angle_deg"])
            k = math.copysign(1 / r, theta)
            parts.append((abs(theta) * r, k, k))
    else:
        r = c["centerline_radius_m"]
        for idx, sign in enumerate(c["turn_signs"]):
            if idx:
                parts.append((c["transition_straight_m"], 0, 0))
            parts.append((math.radians(c["arc_angle_deg"]) * r, sign / r, sign / r))
    parts.append((c["exit_straight_m"], 0, 0))
    return parts


def simple(points, closed=False):
    """Reject crossings/touches of non-neighbour segments using bounding circles."""
    if closed:
        points = np.vstack([points, points[0]])
    a = points[:-1]
    v = np.diff(points, axis=0)
    lengths = np.linalg.norm(v, axis=1)
    assert min(lengths) > 1e-10
    # Long closing caps are subdivided to keep spatial search local.
    if max(lengths) > 0.1:
        dense = np.vstack(
            [
                np.linspace(a[i], a[i] + v[i], math.ceil(z / 0.05), endpoint=False)
                if z > 0.1
                else a[i : i + 1]
                for i, z in enumerate(lengths)
            ]
        )
        return simple(dense if closed else np.vstack([dense, points[-1]]), closed)
    i, j = cKDTree(a + v / 2).query_pairs(max(lengths) + 1e-10, output_type="ndarray").T
    mask = (j - i > 1) & ((j - i < len(a) - 1) if closed else True)
    i, j = i[mask], j[mask]
    delta = a[j] - a[i]

    def cross(u, w):
        return u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]

    # Collinear disjoint segments are excluded by their boxes.
    lo = np.minimum(a, a + v)
    hi = np.maximum(a, a + v)
    overlap = (np.maximum(lo[i], lo[j]) <= np.minimum(hi[i], hi[j]) + 1e-12).all(axis=1)
    hit = (cross(v[i], delta) * cross(v[i], delta + v[j]) <= 0) & (
        cross(v[j], -delta) * cross(v[j], v[i] - delta) <= 0
    )
    return not np.any(hit & overlap)


def layout(c, sign, cfg):
    parts = segments(c)
    steps = []
    curvature = []
    for length, k0, k1 in parts:
        n = math.ceil(length / cfg["e4_mesh_m"])
        steps.extend([length / n] * n)
        curvature.extend(k0 + (k1 - k0) * (np.arange(n) + 0.5) / n)
    ds = np.array(steps)
    s = np.r_[0, np.cumsum(ds)]
    k = sign * np.array(curvature)
    yaw = np.r_[0, np.cumsum(ds * k)]
    mid = (yaw[:-1] + yaw[1:]) / 2
    xy = np.vstack(([0, 0], np.cumsum(ds[:, None] * np.c_[np.cos(mid), np.sin(mid)], axis=0)))
    normal = np.c_[-np.sin(yaw), np.cos(yaw)]
    half = c["clear_width_m"] / 2
    left, right = xy + half * normal, xy - half * normal
    if not simple(xy) or not simple(np.vstack([left, right[::-1]]), True):
        raise ValueError("self-intersecting road " + c["case"])

    def interpolate(at):
        return np.column_stack([np.interp(at, s, v) for v in (xy[:, 0], xy[:, 1], yaw)])

    station = np.arange(0, s[-1], c["cone_spacing_m"])
    base = interpolate(station)
    side = np.tile([1, -1], len(base))
    tangent = np.repeat(np.c_[np.cos(base[:, 2]), np.sin(base[:, 2])], 2, axis=0)
    outward = side[:, None] * tangent[:, ::-1] * [-1, 1]
    foot = settings["cone_specs"]["small_cone_footprint_m"][0] / 2
    nominal = base[:, :2].repeat(2, axis=0) + outward * (half + foot)

    # Minimum distance from sampled centreline to oriented square (all road segments).
    def clearance(cones):
        diff = xy[:, None, :] - cones
        u = np.maximum(abs((diff * tangent).sum(axis=2)) - foot, 0)
        v = np.maximum(abs((diff * outward).sum(axis=2)) - foot, 0)
        return np.hypot(u, v).min(axis=0)

    correction = np.maximum(half - clearance(nominal), 0)
    correction[correction > 1e-8] += 0.00005
    cones = nominal + outward * correction[:, None]
    if min(clearance(cones)) < half - 1e-9 or cKDTree(cones).query_pairs(2 * foot * np.sqrt(2)):
        raise ValueError("footprint clearance " + c["case"])
    vmax = c.get("speed_mps", c.get("speed_profile", {}).get("straight_speed_mps"))
    limit = settings["tracks"]["tier2_design"]["max_lateral_accel_mps2"]
    cap = np.minimum(vmax**2, limit / np.maximum(abs(k), 1e-15))
    speed2 = np.minimum(np.r_[cap[0], cap], np.r_[cap, cap[-1]])
    for i in range(len(ds) - 1, -1, -1):
        speed2[i] = min(speed2[i], speed2[i + 1] + 2 * cfg["e4_braking"] * ds[i])
    for i in range(len(ds)):
        speed2[i + 1] = min(speed2[i + 1], speed2[i] + 2 * cfg["e4_accel"] * ds[i])
    speed = np.sqrt(speed2)
    time = np.r_[0, np.cumsum(2 * ds / (speed[:-1] + speed[1:]))]
    ticks = np.arange(0, time[-1], 1 / c["pose_rate_hz"])
    travel = np.interp(ticks, time, s)
    p = interpolate(travel)
    p[:, 2] = wrap(p[:, 2])
    end = s[-1] - (parts[-1][0] if parts[-1][1] == 0 else 0)
    labels = np.where(travel < parts[0][0], "entry", np.where(travel < end, "turn", "exit"))
    cone_k = np.interp(station, s[:-1], k).repeat(2)
    zone = np.sign(cone_k) * side
    station_yaw = base[:, 2]
    arc_spacing = np.diff(station)[:, None] - np.diff(station_yaw)[:, None] * np.array([1, -1]) * (
        half + foot
    )
    chord = np.linalg.norm(np.diff(cones.reshape(-1, 2, 2), axis=0), axis=2)
    meta = dict(
        name=c["case"] + ("-L" if sign == 1 else "-R"),
        generated=len(cones),
        s=travel.tolist(),
        time=ticks.tolist(),
        speed=np.interp(ticks, time, speed).tolist(),
        curvature=k[np.searchsorted(s[1:], travel)].tolist(),
        phase=labels.tolist(),
        cones=cones.tolist(),
        side=side.tolist(),
        zone=zone.tolist(),
        offset=correction.tolist(),
        spacing=arc_spacing.tolist(),
        chord=chord.tolist(),
        length=float(s[-1]),
        angle=float(yaw[-1]),
        clearance=float(min(clearance(cones))),
        boundary=np.stack([left[::10], right[::10]]).tolist(),
    )
    return p, meta


def observe(geometry, seed, noise=True):
    p, meta = geometry
    ticks = np.array(meta["time"])
    cones = np.array(meta["cones"])
    d, truth = measurements(
        meta["name"], modes[1], seed, noise, ticks, p, cones, np.diff(meta["s"]), np.diff(ticks)
    )
    seen = np.argmin(np.linalg.norm(truth[1][:, None] - cones, axis=2), axis=1)
    return d, truth, dict(meta, seen_ids=seen.tolist())
