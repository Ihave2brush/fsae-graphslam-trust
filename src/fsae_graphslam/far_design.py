"""Fixed-cardinality D design with a squared per-landmark far-count deficit."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .large import LargeDesign, gains, logdet, update
from .reliable import Reliable


class FarDesign(LargeDesign):
    # Both solvers dispatch through polytope and continuous.
    certificate = Reliable.certificate
    slsqp = Reliable.slsqp

    def __init__(self, d, x, far=12, quota=2, penalty=0.2):
        super().__init__(d, x)
        if quota < 1 or int(quota) != quota or penalty < 0 or far < 0:
            raise ValueError("far design")
        self.far = np.linalg.norm(d.obs, axis=1) >= far
        self.q = quota
        self.weight = penalty
        self.n = len(x)

    def deficit(self, c):
        return np.maximum(0, 1 - c / self.q) ** 2

    def score(self, ids):
        ids = np.asarray(ids, int)
        counts = np.bincount(self.d.cone[ids], self.far[ids], minlength=self.d.count)
        return logdet(self.matrix(ids)) / self.n - self.weight * self.deficit(counts).mean()

    def continuous(self, x, b):
        z, u = x[: self.k], x[self.k :]
        f, g = self.objective(z)
        return f / self.n - self.weight * np.mean(u * u), np.r_[
            g / self.n, -2 * self.weight * u / len(u)
        ]

    def polytope(self, b):
        self.check(b)
        k, L = self.k, self.d.count
        group = sparse.csc_matrix((np.ones(k), (self.d.cone, np.arange(k))), shape=(L, k))
        A = sparse.bmat(
            [
                [np.ones((1, k)), None],
                [-group, None],
                [-group.multiply(self.far / self.q), -sparse.eye(L)],
            ],
            format="csc",
        )
        eye = sparse.eye(k + L)
        A = sparse.vstack([A, eye, -eye], format="csc")
        rhs = np.r_[b, -np.ones(2 * L), np.ones(k + L), np.zeros(k + L)]
        v = 1 / np.bincount(self.d.cone)[self.d.cone]
        z = v + (1 - v) * (b - L) / max(k - L, 1)
        return A, rhs, np.r_[z, np.ones(L)]

    def greedy(self, b, lazy=True, trace=None):
        self.check(b)
        seed = np.array([g[0] for g in self.groups])
        if b == len(seed):
            return seed
        if b == self.k and trace is None:
            return np.arange(b)
        active = np.ones(self.k, bool)
        active[seed] = False
        counts = self.far[seed].astype(int)
        inv = np.ascontiguousarray(
            cho_solve(cho_factor(self.matrix(seed).toarray()), np.eye(self.n))
        )
        bound = np.full(self.k, np.inf)
        for _ in range(b - len(seed)):
            c = counts[self.d.cone]
            bonus = self.weight / self.d.count * (self.deficit(c) - self.deficit(c + self.far))
            mask = active.copy()
            if lazy and active.sum() > 16:
                mask &= bound >= np.partition(bound[active], -16)[-16]
            bound[mask] = gains(inv, self.columns, self.local, mask)[mask] / self.n + bonus[mask]
            other = active & ~mask & (bound >= bound[mask].max() - 1e-10)
            if other.any():
                bound[other] = (
                    gains(inv, self.columns, self.local, other)[other] / self.n + bonus[other]
                )
            j = np.flatnonzero(active & (bound >= bound[active].max() - 1e-11))[0]
            if trace is not None:
                trace.append((int(j), float(bound[j] - bonus[j]), float(bonus[j])))
            active[j] = False
            counts[self.d.cone[j]] += int(self.far[j])
            cols = self.columns[j]
            V = inv[:, cols] @ self.local[j].T
            chol = np.linalg.cholesky(np.eye(2) + self.local[j] @ V[cols])
            update(inv, np.ascontiguousarray(V @ np.linalg.inv(chol).T))
        return np.flatnonzero(~active)
