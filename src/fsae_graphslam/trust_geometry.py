"""Track metadata belongs to the generator/evaluator, never the estimator."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial import cKDTree

from .elements import elements, layout, observe
from .loop import spec, track
from .simulation import center, measurements, modes, simulate, tier, variants


@dataclass
class Geometry:
    travel: np.ndarray
    phase: np.ndarray
    original: np.ndarray
    side: np.ndarray
    edges: set[tuple[int, int]]  # original physical IDs, never compressed after dropout
    orange: np.ndarray


def physical_ids(points, seen):
    distance, ids = cKDTree(points).query(seen)
    if np.any(distance > 1e-7) or len(np.unique(ids)) != len(ids):
        raise ValueError("ambiguous landmark mapping")
    return ids


def scene(name, seed, noise=True):
    if name in ("rule_accel_2027", "rule_skidpad_2027"):
        from .venues import venue

        ticks, p, points, travel, phase, side, edges, orange = venue(name)
        d, t = measurements(
            name, modes[1], seed, noise, ticks, p, points, np.diff(travel), np.diff(ticks)
        )
        ids = physical_ids(points, t[1])
        return d, t, Geometry(travel, phase, ids, side[ids], edges, orange[ids])
    variant = next((v for v in variants if v["id"] == name), None)
    closed = name == spec["id"]
    if variant:
        c = tier["shared_defaults"] | variant
        d, t = simulate(variant, modes[1], seed, noise)
        travel = d.time_s * c["speed_mps"]
        stations = np.arange(0, c["total_length_m"] + 1e-10, c["cone_spacing_m"])
        base = center(stations, c["curvature_inv_m"], c["entry_straight_m"])
        normal = np.c_[-np.sin(base[:, 2]), np.cos(base[:, 2])]
        points = (
            base[:, None, :2]
            + normal[:, None, :]
            * np.array([1, -1])[None, :, None]
            * c["centerline_cone_width_m"]
            / 2
        ).reshape(-1, 2)
        ids = physical_ids(points, t[1])
        phase = np.where(travel < c["entry_straight_m"], "entry", "test")
    elif closed:
        ticks, p, points, travel = track()
        d, t = measurements(
            name, modes[1], seed, noise, ticks, p, points, np.diff(travel), np.diff(ticks)
        )
        ids = physical_ids(points, t[1])
        phase = np.where(travel < 0, "staging", "lap")
    else:
        case, _, direction = name.rpartition("-")
        c = next((v for v in elements if v["case"] == case), None)
        if c is None or direction not in ("L", "R"):
            raise ValueError(name)
        cfg = yaml.safe_load(Path("configs/sweep.yaml").read_text())
        d, t, meta = observe(layout(c, 1 if direction == "L" else -1, cfg), seed, noise)
        ids = np.asarray(meta["seen_ids"])
        travel, phase = np.asarray(meta["s"]), np.asarray(meta["phase"])
    orange = (ids < 2) if closed else np.zeros(len(ids), bool)
    allowed = set(ids[~orange].tolist())
    edges = {(k, k + 2) for k in allowed if k + 2 in allowed}
    return d, t, Geometry(travel, phase, ids, 1 - 2 * (ids % 2), edges, orange)
