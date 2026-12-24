from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.sparse.linalg import spsolve

from .types import Dataset


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rotation(a):
    c, s = np.cos(a), np.sin(a)
    return np.stack([c, -s, s, c], axis=-1).reshape(-1, 2, 2)


def apply(matrix, v):
    return (matrix @ v[..., None])[..., 0]


def unpack(d, x):
    cut = 3 * (len(d.time_s) - 1)
    return np.vstack(([0.0, 0.0, 0.0], x[:cut].reshape(-1, 3))), x[cut:].reshape(-1, 2)


def initialize(d: Dataset, mode="first"):
    if mode not in ("first", "median"):
        raise ValueError(mode)
    yaw = wrap(np.r_[0, np.cumsum(d.odom[:, 2])])
    rot = rotation(yaw)
    xy = np.vstack(([0, 0], np.cumsum(apply(rot[:-1], d.odom[:, :2]), axis=0)))
    ids = np.lexsort((d.pose, d.cone))
    seen, first = np.unique(d.cone[ids], return_index=True)
    if len(seen) != d.count:
        raise ValueError("uncovered landmark")
    rows = ids[first]
    poses = d.pose[rows]
    landmarks = xy[poses] + apply(rot[poses], d.obs[rows])
    if mode == "median":
        points = xy[d.pose] + apply(rot[d.pose], d.obs)
        landmarks = np.array([np.median(points[d.cone == j], axis=0) for j in seen])
    return np.r_[np.c_[xy, yaw][1:].ravel(), landmarks.ravel()]


def linearize(d, x, ids=None, free_anchor=False):
    """Whiten measurement minus prediction. Free anchor used only for rank tests."""
    if free_anchor:
        p = x[: 3 * len(d.time_s)].reshape(-1, 3)
        m = x[3 * len(p) :].reshape(-1, 2)
    else:
        p, m = unpack(d, x)
    ids = np.arange(len(d.obs)) if ids is None else np.asarray(ids, dtype=int)
    n = len(p)
    i, j = d.pose[ids], d.cone[ids]
    rt = rotation(-p[:, 2])
    delta = apply(rt[:-1], np.diff(p[:, :2], axis=0))
    q = apply(rt[i], m[j] - p[i, :2])
    ro = d.odom - np.c_[delta, np.diff(p[:, 2])]
    ro[:, 2] = wrap(ro[:, 2])
    rm = d.obs[ids] - q
    w = d.Wm[ids]
    residual = np.r_[apply(d.Wo, ro).ravel(), apply(w, rm).ravel()]
    # Assemble only nonzero factor blocks.
    blocks = []

    def add(rows, cols, b):
        rr = rows[:, None, None] + np.arange(b.shape[1])[None, :, None]
        cc = cols[:, None, None] + np.arange(b.shape[2])[None, None, :]
        blocks.append([v.ravel() for v in np.broadcast_arrays(rr, cc, b)])

    a = np.zeros((n - 1, 3, 3))
    a[:, :2, :2] = rt[:-1]
    a[:, 2, 2] = 1
    rows = 3 * np.arange(n - 1)
    add(rows, rows + 3, -d.Wo @ a)
    a[:, :2, 2] = delta[:, ::-1] * [-1, 1]
    add(rows, rows, d.Wo @ a)
    rows = 3 * (n - 1) + 2 * np.arange(len(i))
    add(rows, 3 * n + 2 * j, -w @ rt[i])
    add(rows, 3 * i, w @ np.dstack((rt[i], q[:, ::-1] * [-1, 1])))
    r, c, v = [np.concatenate(t) for t in zip(*blocks, strict=True)]
    jac = sparse.csr_matrix((v, (r, c)), shape=(len(residual), 3 * n + 2 * d.count))
    return residual, jac if free_anchor else jac[:, 3:]


def huber_terms(r, cut, delta):
    """Block Huber cost and IRLS weights, retaining quadratic odometry."""
    t = np.linalg.norm(r[cut:].reshape(-1, 2), axis=1)
    weights = delta / np.maximum(t, delta)
    value = np.where(t <= delta, 0.5 * t * t, delta * (t - 0.5 * delta))
    return float(r[:cut] @ r[:cut] / 2 + value.sum()), weights


def optimize(d, x, method="GN", ids=None, max_iter=60, tol=1e-9, huber=None):
    if huber is not None and (method != "GN" or not np.isfinite(huber) or huber <= 0):
        raise ValueError("positive GN Huber threshold required")
    start = perf_counter()
    if method not in ("GN", "LM"):
        raise ValueError(method)
    ids = np.arange(len(d.obs)) if ids is None else np.asarray(ids)
    if (
        ids.size == 0
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
        or np.any(ids >= len(d.obs))
        or len(np.unique(ids)) != len(ids)
    ):
        raise ValueError("invalid factors")
    if len(np.unique(d.cone[ids])) != d.count:
        raise ValueError("rank deficient: uncovered landmark")
    damping = 0.001 if method == "LM" else 0.0
    history = []
    reason = "limit"
    for iteration in range(max_iter + 1):
        r, J = linearize(d, x, ids)
        if huber is not None:
            cut = 3 * len(d.odom)
            cost, weights = huber_terms(r, cut, huber)
            scale = np.r_[np.ones(cut), np.sqrt(weights).repeat(2)]
            r = r * scale
            J = J.multiply(scale[:, None]).tocsr()
        H = (J.T @ J).tocsc()
        g = J.T @ r
        if huber is None:
            cost = float(r @ r / 2)
        grad = float(np.linalg.norm(g, np.inf))
        history.append([cost, grad, damping])
        if grad < tol:
            reason = "gradient"
            break
        if iteration == max_iter:
            break
        system = H + sparse.diags(damping * H.diagonal())
        step = solve(system.toarray(), -g, assume_a="pos") if len(x) < 100 else spsolve(system, -g)
        if not np.isfinite(step).all():
            reason = "singular"
            break
        if np.linalg.norm(step, np.inf) < tol and damping < 1:
            reason = "step"
            break
        trial = x + step
        trial[2 : 3 * (len(d.time_s) - 1) : 3] = wrap(trial[2 : 3 * (len(d.time_s) - 1) : 3])
        if method == "LM":
            new_r, _ = linearize(d, trial, ids)
            if new_r @ new_r >= 2 * cost:
                damping *= 10
                continue
            damping /= 3
        x = trial
    return x, dict(
        reason=reason,
        iterations=iteration,
        history=history,
        trace=float(H.diagonal().sum()),
        seconds=perf_counter() - start,
    )
