"""Synthetic D.9/D.10 geometry. Path distance zero is the timing line."""

import numpy as np

from .core import wrap
from .simulation import settings
from .trust_plan import PLAN


def venue(name):
    cfg = settings["tracks"]["tier2_official_2027_layouts"][name]
    opts = PLAN["venue"]
    accel = name == "rule_accel_2027"
    staging = cfg["staging_front_behind_start_m"] + opts["front_offset_m"]
    radius = cfg.get("centerline_radius_m")
    lap = 0 if accel else 2 * np.pi * radius
    finish = cfg["course_length_m"] if accel else 4 * lap
    exit_length = opts["exit_length_m"]
    if not 0 < exit_length <= cfg["finish_stop_max_m"]:
        raise ValueError("exit length")
    speed = cfg["speed_mps"]
    end = (staging + finish + exit_length) / speed
    ticks = np.r_[np.arange(0, end, 1 / cfg["pose_rate_hz"]), end]
    travel = ticks * speed - staging
    poses = np.c_[travel, np.zeros((len(ticks), 2))]
    phase = np.where(travel < 0, "entry", np.where(travel < finish, "timed", "exit"))
    cones, side, orange = [], [], []
    edges = set()

    def add(x, y, border, marker=False):
        cones.append([x + staging, y])
        side.append(border)
        orange.append(marker)
        return len(cones) - 1

    large = settings["cone_specs"]["large_cone_footprint_m"][0]
    small = settings["cone_specs"]["small_cone_footprint_m"][0]
    dx = opts["line_marker_offset_m"]
    if accel:
        width = cfg["min_clear_width_m"]
        for sign in (1, -1):
            line = [
                add(s, sign * cfg["centerline_cone_width_m"] / 2, sign)
                for s in np.arange(cfg["cone_spacing_m"], finish, cfg["cone_spacing_m"])
            ]
            edges.update(zip(line[:-1], line[1:], strict=True))
            for clock in (0, finish):
                for s in (clock - dx, clock + dx):
                    add(s, sign * (width + large) / 2, sign, marker=True)
            for s in np.arange(
                finish + cfg["cone_spacing_m"], finish + exit_length, cfg["cone_spacing_m"]
            ):
                add(s, sign * (width + small) / 2, sign, marker=True)
    else:
        width = cfg["entry_exit_lane_width_m"]
        poses[travel >= finish, 0] -= finish
        for turn, sign in enumerate((-1, -1, 1, 1)):
            mask = (travel >= turn * lap) & (travel < (turn + 1) * lap)
            theta = (travel[mask] - turn * lap) / radius
            poses[mask] = np.c_[
                radius * np.sin(theta), sign * radius * (1 - np.cos(theta)), wrap(sign * theta)
            ]
            phase[mask] = ("R1", "R2", "L1", "L2")[turn]
        for sign in (-1, 1):
            opening = np.deg2rad(opts["outer_opening_half_deg"])
            for inner in (True, False):
                ring = "inner" if inner else "outer"
                count = cfg[ring + "_circle_cones_each"]
                angles = (
                    np.arange(count) * 2 * np.pi / count
                    if inner
                    else np.linspace(opening, 2 * np.pi - opening, count)
                )
                # Rule diagram gives the edge of the driving path, clear of the bases.
                r = cfg[ring + "_circle_diameter_m"] / 2 + (-1 if inner else 1) * small / 2
                ids = []
                for angle in angles:
                    ids.append(
                        add(
                            r * np.sin(angle),
                            sign * (cfg["circle_centers_apart_m"] / 2 - r * np.cos(angle)),
                            sign if inner else -sign,
                        )
                    )
                edges.update(zip(ids[:-1], ids[1:], strict=True))
                if inner:
                    edges.add((ids[-1], ids[0]))
            gate = opts["gate_station_m"]
            add(-gate, sign * (width + small) / 2, sign, marker=True)
            add(gate, sign * (width + small) / 2, sign, marker=True)
            for x in (-dx, dx):
                add(x, sign * (width + large) / 2, sign, marker=True)
    poses[:, 0] += staging
    return (
        ticks,
        poses,
        np.array(cones),
        travel,
        phase,
        np.array(side),
        edges,
        np.array(orange),
    )
