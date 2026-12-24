"""Development generator. Keep source-row and landmark maps on the evaluator side."""

from dataclasses import dataclass

import numpy as np

from .simulation import modes, settings
from .types import Dataset


def nominal(obs, mode):
    model = settings["noise_scenarios"]["observation_modes"][mode]
    r = np.maximum(np.linalg.norm(obs, axis=1), settings["sensor"]["range_assumptions_m"]["r_min"])
    if mode == modes[0]:
        sig = np.broadcast_to(model["sigma_xy_m"], obs.shape)
    else:
        sig = np.column_stack(
            [
                np.polynomial.polynomial.polyval(r, model[key])
                for key in ("sigma_x_coeffs", "sigma_y_coeffs")
            ]
        )
    return sig[:, :, None] ** 2 * np.eye(2)


@dataclass
class View:
    data: Dataset
    rows: np.ndarray
    landmarks: np.ndarray


def subset(d, rows, frames, obs, R):
    rows = np.asarray(rows, dtype=int)
    if frames < 2 or not len(rows):
        return None
    if frames > len(d.time_s) or np.any(d.pose[rows] >= frames) or np.any(np.diff(rows) <= 0):
        raise ValueError("invalid prefix or source order")
    seen, first, cone = np.unique(d.cone[rows], return_index=True, return_inverse=True)
    order = np.argsort(first)
    local = np.argsort(order)[cone]
    data = Dataset(
        d.dataset_id + f":{frames}",
        d.time_s[:frames],
        d.odom[: frames - 1],
        d.Q[: frames - 1],
        d.pose[rows],
        local,
        obs[rows],
        R[rows],
        len(seen),
        d.seed,
        d.config,
    )
    return View(data, rows, seen[order])


def prefix(view, frames):
    d = view.data
    out = subset(d, np.flatnonzero(d.pose < frames), frames, d.obs, d.R)
    if out is not None:
        out.rows = view.rows[out.rows]
        out.landmarks = view.landmarks[out.landmarks]
    return out


def disturbances(n, seed, *, pulse=0.0, ar=0.0, phi=0.85):
    if not 0 <= pulse <= 1 or not 0 <= phi < 1 or ar < 0:
        raise ValueError("invalid shock")
    rng = np.random.default_rng([seed, 301])
    hit = rng.random(n) < pulse
    shift = hit[:, None] * rng.normal(size=(n, 2))
    if ar:
        noise = np.random.default_rng([seed, 302]).normal(size=(n, 2)) * ar
        noise[1:] *= np.sqrt(1 - phi**2)
        for i in range(1, n):
            noise[i] += phi * noise[i - 1]
        return shift, noise
    return shift, np.zeros_like(shift)


def generate(
    d,
    mode,
    *,
    covariance="measured",
    outlier=0.0,
    drop=0.0,
    pulse=0.0,
    ar=0.0,
    phi=0.85,
    amplitude=0.5,
):
    """Translation stress in metres. Audit arrays are never passed to selection."""
    if not 0 <= outlier <= 1 or not 0 <= drop <= 1 or amplitude < 0:
        raise ValueError("invalid rates")
    if covariance == "legacy_true":
        if any((outlier, drop, pulse, ar)):
            raise ValueError("legacy replay only")
        return View(d, np.arange(len(d.obs)), np.arange(d.count)), {}
    if covariance != "measured":
        raise ValueError(covariance)
    k = len(d.obs)
    rng = np.random.default_rng([d.seed, 303])
    bad = rng.random(k) < outlier
    angle = rng.uniform(-np.pi, np.pi, k)
    offset = bad[:, None] * amplitude * np.c_[np.cos(angle), np.sin(angle)]
    shock, drift = disturbances(len(d.time_s), d.seed, pulse=pulse, ar=ar, phi=phi)
    shift = amplitude * shock + drift
    obs = d.obs + offset + shift[d.pose]
    keep = np.random.default_rng([d.seed, 304]).random(k) >= drop
    v = subset(d, np.flatnonzero(keep), len(d.time_s), obs, nominal(obs, mode))
    return v, dict(shift=shift, bad=bad, keep=keep, offset=offset)
