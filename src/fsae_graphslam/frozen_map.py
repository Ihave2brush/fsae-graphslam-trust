"""Causal fixed-map GN. No landmark ID, true pose or lap reset in the estimator."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .core import apply, rotation, wrap
from .trust import Loss

STRIDE = 5
WINDOW = 10
GATE = 1.5


@dataclass(frozen=True)
class Stream:
    odom: np.ndarray
    wo: np.ndarray
    frame: np.ndarray
    obs: np.ndarray
    wm: np.ndarray
    color: np.ndarray


def predict(anchor, odom):
    yaw = wrap(anchor[2] + np.r_[0, np.cumsum(odom[:, 2])])
    return np.c_[anchor[:2] + np.cumsum(apply(rotation(yaw[:-1]), odom[:, :2]), axis=0), yaw[1:]]


def match(tree, colors, poses, frame, obs, color):
    points = poses[frame, :2] + apply(rotation(poses[frame, 2]), obs)
    pairs = tree.query_ball_point(points, GATE)
    out = np.full(len(frame), -1, int)
    for f in np.unique(frame):
        rows = np.flatnonzero(frame == f)
        ids = np.unique([j for i in rows for j in pairs[i] if colors[j] == color[i]]).astype(int)
        if not len(ids):
            continue
        dist = np.linalg.norm(points[rows, None] - tree.data[ids], axis=-1)
        legal = (color[rows, None] == colors[ids]) & (dist <= GATE)
        cost = np.where(legal, dist, 1e6)
        i, j = linear_sum_assignment(np.c_[cost, np.full((len(rows), len(rows)), GATE + 1e-9)])
        ok = j < len(ids)
        out[rows[i[ok]]] = ids[j[ok]]
    return out


def system(p, odom, wo, frames, obs, wm, targets):
    """Analytic residual Jacobian with fixed pose zero and constant landmarks."""
    n = len(odom)
    k = len(obs)
    rt = rotation(-p[:, 2])
    delta = apply(rt[:-1], np.diff(p[:, :2], axis=0))
    ro = odom - np.c_[delta, np.diff(p[:, 2])]
    ro[:, 2] = wrap(ro[:, 2])
    q = apply(rt[frames], targets - p[frames, :2])
    r = np.concatenate((apply(wo, ro).ravel(), apply(wm, obs - q).ravel()))
    jac = np.zeros((3 * n + 2 * k, 3 * (n + 1)))
    a = np.zeros((n, 3, 3))
    a[:, :2, :2] = rt[:-1]
    a[:, 2, 2] = 1
    row = 3 * np.arange(n)[:, None, None]
    ix = np.arange(3)
    jac[row + ix[:, None], row + 3 + ix] = -wo @ a
    a[:, :2, 2] = delta[:, ::-1] * [-1, 1]
    jac[row + ix[:, None], row + ix] = wo @ a
    jac[3 * n + 2 * np.arange(k)[:, None, None] + ix[:2, None], 3 * frames[:, None, None] + ix] = (
        wm @ np.dstack((rt[frames], q[:, ::-1] * [-1, 1]))
    )
    return r, jac[:, 3:]


def refine(p, odom, wo, frames, obs, wm, targets, model, params):
    loss = Loss.prepare(obs, model, **params)
    cut = 3 * len(odom)
    x = p.copy()
    for i in range(241):
        r, j = system(x, odom, wo, frames, obs, wm, targets)
        _, w = loss.terms(r, cut)
        jt = j.T.copy()
        jt[:, cut:] *= w.repeat(2)
        g = jt @ r
        if not np.isfinite(g).all():
            break
        if abs(g).max() < 1e-9:
            return x, "gradient", i
        if i == 240:
            break
        try:
            step = np.linalg.solve(jt @ j, -g)
        except np.linalg.LinAlgError:
            break
        if abs(step).max() < 1e-9:
            return x, "step", i
        x[1:] += step.reshape(-1, 3)
        x[:, 2] = wrap(x[:, 2])
    return p, "failed", i


def localize(stream, world, colors, history, model, params, faults):
    """Carry the previous terminal pose into a new sliding window. Keep published poses."""
    a = stream
    n = len(a.odom)
    tree = cKDTree(world)
    poses = np.empty((n + 1, 3))
    poses[0] = history
    assigned = np.full(len(a.frame), -1, int)
    rows = []
    # The first sample duplicates the preceding finish; count each timestamp only once.
    for prev in range(0, n, STRIDE):
        stop = min(prev + STRIDE, n)
        start = max(0, stop - WINDOW)
        poses[prev + 1 : stop + 1] = predict(poses[prev], a.odom[prev:stop])
        lo, hi = np.searchsorted(a.frame, [prev + 1, stop + 1])
        assigned[lo:hi] = match(tree, colors, poses, a.frame[lo:hi], a.obs[lo:hi], a.color[lo:hi])
        changed = 0
        for f in range(prev + 1, stop + 1):
            for i, j in faults.get(f, ()):
                if assigned[i] >= 0 and assigned[j] >= 0:
                    assigned[i], assigned[j] = assigned[j], assigned[i]
                    changed += 2
        first = np.searchsorted(a.frame, start + 1)
        ids = first + np.flatnonzero(assigned[first:hi] >= 0)
        count = int(np.sum(assigned[lo:hi] >= 0))
        if len(ids):
            x, reason, it = refine(
                poses[start : stop + 1],
                a.odom[start:stop],
                a.wo[start:stop],
                a.frame[ids] - start,
                a.obs[ids],
                a.wm[ids],
                world[assigned[ids]],
                model,
                params,
            )
            poses[start : stop + 1] = x
        else:
            reason, it = "odometry", 0
        rows.append((stop, *poses[stop], count, hi - lo, changed, reason, it))
    return rows
