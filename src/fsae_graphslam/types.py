from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    """Row IDs are zero based. Odometry row i joins i to i+1."""

    dataset_id: str
    time_s: np.ndarray
    odom: np.ndarray
    Q: np.ndarray
    pose: np.ndarray
    cone: np.ndarray
    obs: np.ndarray
    R: np.ndarray
    count: int
    seed: int = 0
    config: str = "micro"
    schema_version: str = "1.0"
    model: str = "cartesian"

    def __post_init__(self):
        n, k = len(self.time_s), len(self.obs)
        if (
            n < 2
            or self.count < 1
            or self.model != "cartesian"
            or not np.all(np.diff(self.time_s) > 0)
        ):
            raise ValueError("invalid timeline or model")
        for name, shape in dict(
            time_s=(n,), odom=(n - 1, 3), Q=(n - 1, 3, 3), obs=(k, 2), R=(k, 2, 2)
        ).items():
            a = np.asarray(getattr(self, name), float)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(name)
            setattr(self, name, a)
        for ids, limit in [(self.pose, n), (self.cone, self.count)]:
            if (
                ids.shape != (k,)
                or ids.dtype.kind not in "iu"
                or np.any((ids < 0) | (ids >= limit))
            ):
                raise ValueError("invalid index")
        for cov in [self.Q, self.R]:
            if not np.allclose(cov, cov.transpose(0, 2, 1), atol=1e-14, rtol=1e-12):
                raise ValueError("asymmetric covariance")
        self.Wo = np.linalg.inv(np.linalg.cholesky(self.Q))
        self.Wm = np.linalg.inv(np.linalg.cholesky(self.R))
