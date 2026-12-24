from pathlib import Path

import numpy as np
import yaml

from .core import apply, rotation, unpack, wrap
from .types import Dataset

CONFIG = "configs/layer0_tracks_2027.yaml"
settings = yaml.safe_load(Path(CONFIG).read_text())
tier = settings["tracks"]["tier1_curvature_isolation"]
variants = tier["variants"] + [tier["sparse_straight_comparison"]]
modes = ["constant_cartesian", "distance_dependent_cartesian"]


def center(s, curvature, entry):
    arc = np.maximum(s - entry, 0)
    yaw = arc * curvature
    chord = arc * np.sinc(yaw / (2 * np.pi))
    return np.c_[s - arc + chord * np.cos(yaw / 2), chord * np.sin(yaw / 2), wrap(yaw)]


def simulate(variant, mode, seed, noise=True):
    spec = tier["shared_defaults"] | variant
    length = spec["total_length_m"]
    rate = spec["pose_rate_hz"]
    speed = spec["speed_mps"]
    times = np.arange(round(length / speed * rate) + 1) / rate
    args = (spec["curvature_inv_m"], spec["entry_straight_m"])
    p = center(times * speed, *args)
    base = center(np.arange(0, length + 1e-10, spec["cone_spacing_m"]), *args)
    normal = np.c_[-np.sin(base[:, 2]), np.cos(base[:, 2])]
    cones = (
        base[:, None, :2]
        + normal[:, None, :]
        * np.array([1, -1])[None, :, None]
        * spec["centerline_cone_width_m"]
        / 2
    ).reshape(-1, 2)
    return measurements(spec["id"], mode, seed, noise, times, p, cones, speed / rate, 1 / rate)


def measurements(scene, mode, seed, noise, times, p, cones, ds, dt):
    rt = rotation(-p[:, 2])
    local = (cones[None, :, :] - p[:, None, :2]) @ rt.transpose(0, 2, 1)
    sensor = settings["sensor"]
    ranges = sensor["range_assumptions_m"]
    r = np.linalg.norm(local, axis=2)
    angle = np.arctan2(local[:, :, 1], local[:, :, 0])
    i, j = np.where(
        (r >= ranges["r_min"])
        & (r <= ranges["r_max_nominal"])
        & (abs(angle) <= np.deg2rad(sensor["horizontal_fov_deg"] / 2))
    )
    seen, ids = np.unique(j, return_inverse=True)
    obs = local[i, j]
    odom = np.c_[apply(rt[:-1], np.diff(p[:, :2], axis=0)), wrap(np.diff(p[:, 2]))]
    models = settings["noise_scenarios"]
    rw = models["odometry"]
    std = np.array(
        [
            rw["sigma_x_rw_m_per_sqrt_m"],
            rw["sigma_y_rw_m_per_sqrt_m"],
            rw["sigma_psi_rw_rad_per_sqrt_s"],
        ]
    ) * np.sqrt(np.column_stack(np.broadcast_arrays(ds, ds, dt)))
    model = models["observation_modes"][mode]
    if mode == modes[0]:
        sig = np.broadcast_to(model["sigma_xy_m"], obs.shape)
    else:
        sig = np.column_stack(
            [
                np.polynomial.polynomial.polyval(r[i, j], model[key])
                for key in ("sigma_x_coeffs", "sigma_y_coeffs")
            ]
        )
    if noise:
        rng = np.random.default_rng(seed)
        odom += rng.normal(size=odom.shape) * std
        obs += rng.normal(size=obs.shape) * sig
    Q = np.broadcast_to(std**2, odom.shape)[:, :, None] * np.eye(3)
    R = sig[:, :, None] ** 2 * np.eye(2)
    d = Dataset(
        f"{scene}-{mode}-{seed}-{noise}",
        times,
        odom,
        Q,
        i,
        ids,
        obs,
        R,
        len(seen),
        seed,
        CONFIG,
    )
    return d, (p, cones[seen])


def errors(d, x, truth):
    p, m = unpack(d, x)
    dp = p - truth[0]
    return [np.linalg.norm(dp[:, :2], axis=1), wrap(dp[:, 2]), np.linalg.norm(m - truth[1], axis=1)]


def rms(e):
    return float(np.sqrt(np.mean(e**2)))
