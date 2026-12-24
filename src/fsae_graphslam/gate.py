"""Causal consistency gate: no injection state or ground truth."""

from dataclasses import replace

import numpy as np

from .core import apply, rotation


def references(d, window):
    # Transport each observation to later frames, exactly as in reliable.risk.
    distance = np.r_[0, np.linalg.norm(d.odom[:, :2], axis=1).cumsum()]
    lookup = np.full((len(distance), d.count), -1)
    lookup[d.pose, d.cone] = np.arange(len(d.obs))
    if (lookup >= 0).sum() != len(d.obs) or np.any(np.diff(d.pose) < 0):
        raise ValueError("duplicate or unordered input")
    rot = rotation(-d.odom[:, 2])
    y, P = d.obs.copy(), d.R.copy()
    active = np.arange(len(y))
    pairs = [[] for _ in y]
    for lag in range(1, len(distance)):
        active = active[d.pose[active] + lag < len(distance)]
        active = active[distance[d.pose[active] + lag] - distance[d.pose[active]] <= window]
        if not len(active):
            break
        f = d.pose[active] + lag
        A = rot[f - 1]
        q = apply(A, y[active] - d.odom[f - 1, :2])
        G = np.concatenate([-A, np.stack([q[:, 1], -q[:, 0]], axis=1)[:, :, None]], axis=2)
        P[active] = A @ P[active] @ A.transpose(0, 2, 1) + G @ d.Q[f - 1] @ G.transpose(0, 2, 1)
        y[active] = q
        ids = lookup[f, d.cone[active]]
        past = active[ids >= 0]
        now = ids[ids >= 0]
        e = d.obs[now] - y[past]
        z = np.linalg.solve(P[past] + d.R[now], e[:, :, None])[:, :, 0]
        for a, b, v in zip(past, now, np.sqrt((e * z).sum(1)), strict=True):
            pairs[b].append((a, v))
    return pairs


def gate(d, mode, *, window, tau, refs, alpha, protect, pairs=None, reset=0):
    if mode not in ("none", "hard", "soft") or refs < 1 or alpha <= 1 or window <= 0 or tau <= 0:
        raise ValueError("gate parameters")
    score = np.full(len(d.obs), np.nan)
    flag = np.zeros(len(score), bool)
    if mode != "none":
        if pairs is None:
            pairs = references(d, window)
        since = np.zeros(d.count, int)
        last = np.full(d.count, -2)
        streak = np.zeros(d.count, int)
        for k, history in enumerate(pairs):
            c = d.cone[k]
            values = [v for j, v in history if j >= since[c] and (mode != "hard" or not flag[j])]
            if len(values) >= refs:
                score[k] = np.median(values)
                flag[k] = score[k] > tau and not (protect and d.pose[k] == 0)
            if reset and flag[k] and mode == "hard":
                streak[c] = streak[c] + 1 if last[c] == d.pose[k] - 1 else 1
                last[c] = d.pose[k]
                if streak[c] >= reset:
                    since[c] = k + 1
                    streak[c] = 0
    keep = np.flatnonzero(~flag) if mode == "hard" else np.arange(len(score))
    if len(np.unique(d.cone[keep])) != d.count:
        return None, keep, score, flag
    if mode == "none":
        return d, keep, score, flag
    R = d.R[keep].copy()
    if mode == "soft":
        R[flag] *= alpha
    return replace(d, pose=d.pose[keep], cone=d.cone[keep], obs=d.obs[keep], R=R), keep, score, flag
