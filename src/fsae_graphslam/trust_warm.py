"""Initialization only. IDs refer to assigned measurements, never source identities."""

from dataclasses import dataclass

import numpy as np

from .core import apply, initialize, rotation, unpack, wrap

MODES = ("W0", "W1", "W2", "W3")


@dataclass
class History:
    poses: np.ndarray
    landmarks: dict

    @classmethod
    def success(cls, d, ids, x):
        poses, m = unpack(d, x)
        return cls(poses, dict(zip(ids, m.copy(), strict=True)))

    @property
    def frame(self):
        return len(self.poses) - 1


def seed_state(d, ids, mode, prev=None):
    if mode not in MODES or len(ids) != d.count or len(set(ids)) != d.count:
        raise ValueError("invalid mode or assigned IDs")
    if mode == "W0" or prev is None:
        return initialize(d, "median")
    if prev.frame >= len(d.odom) or not prev.landmarks.keys() <= set(ids):
        raise ValueError("not a cumulative prefix")
    if mode == "W2":
        x = initialize(d, "median")
        _, m = unpack(d, x)
        for j, k in enumerate(ids):
            if k in prev.landmarks:
                m[j] = prev.landmarks[k]
        return x
    else:
        tail = d.odom[prev.frame :]
        angles = wrap(prev.poses[-1, 2] + np.r_[0.0, np.cumsum(tail[:, 2])])
        xy = prev.poses[-1, :2] + np.cumsum(apply(rotation(angles[:-1]), tail[:, :2]), axis=0)
        p = np.vstack((prev.poses, np.c_[xy, angles[1:]]))
    points = p[d.pose, :2] + apply(rotation(p[d.pose, 2]), d.obs)
    m = np.array(
        [
            prev.landmarks[k]
            if mode != "W1" and k in prev.landmarks
            else np.median(points[d.cone == j], axis=0)
            for j, k in enumerate(ids)
        ]
    )
    return np.r_[p[1:].ravel(), m.ravel()]
