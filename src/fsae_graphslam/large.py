"""Sparse factor assembly and certified tangent bounds for q_j=1."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

from .core import linearize
from .selection import Design, scores, winner

try:
    from numba import njit
except ImportError:

    def njit(fn):
        return fn


@njit
def update(inv, V):
    for i in range(len(inv)):
        a, b = V[i, 0], V[i, 1]
        for j in range(len(inv)):
            inv[i, j] -= a * V[j, 0] + b * V[j, 1]


@njit
def gains(inv, columns, U, available):
    values = np.full(len(columns), -np.inf)
    for i in range(len(columns)):
        if not available[i]:
            continue
        a, b, c = 1.0, 0.0, 1.0
        for j in range(5):
            s, t = 0.0, 0.0
            for k in range(5):
                z = inv[columns[i, j], columns[i, k]]
                s += z * U[i, 0, k]
                t += z * U[i, 1, k]
            a += s * U[i, 0, j]
            b += t * U[i, 0, j]
            c += t * U[i, 1, j]
        values[i] = np.log(a * c - b * b)
    return values


def logdet(H):
    # Covered graphs are SPD by the full odometry chain and Cartesian observations.
    return float(np.log(abs(splu(H).U.diagonal())).sum())


class LargeDesign(Design):
    def __init__(self, d, x=None):
        self.d = d
        self.k = len(d.obs)
        self.groups = [np.flatnonzero(d.cone == j) for j in range(d.count)]
        if any(not len(g) for g in self.groups):
            raise ValueError("uncovered")
        if x is None:
            return
        J = linearize(d, x)[1]
        cut = 3 * (len(d.time_s) - 1)
        self.base = (J[:cut].T @ J[:cut]).tocsc()
        self.obs = J[cut:]
        pose = 3 * (d.pose[:, None].astype(int) - 1) + np.arange(3)
        self.columns = np.c_[pose.clip(min=0), cut + 2 * d.cone[:, None] + np.arange(2)]
        self.local = np.asarray(
            self.obs[np.arange(2 * self.k)[:, None], self.columns.repeat(2, 0)].toarray()
        ).reshape(self.k, 2, 5)
        self.local[d.pose == 0, :, :3] = 0

    def weighted(self, z):
        return self.base + self.obs.T @ self.obs.multiply(z.repeat(2)[:, None])

    def matrix(self, ids):
        rows = self.obs[(2 * np.asarray(ids)[:, None] + np.arange(2)).ravel()]
        return self.base + rows.T @ rows

    def greedy(self, b):
        self.check(b)
        if b == self.k:
            return tuple(range(b))
        initial = self.baseline(self.d.count, None, True)
        if b == len(initial):
            return initial
        active = np.ones(self.k, bool)
        active[list(initial)] = False
        H = self.matrix(initial)
        current = logdet(H)
        inv = np.ascontiguousarray(cho_solve(cho_factor(H.toarray()), np.eye(H.shape[0])))
        bounds = np.full(self.k, np.inf)
        for _ in range(b - len(initial)):
            # Previous gains are upper bounds. Refresh top batch and all possible ties.
            candidates = np.where(active, bounds, -np.inf)
            top = np.partition(candidates, -min(16, active.sum()))[-min(16, active.sum())]
            mask = active & (bounds >= top)
            bounds[mask] = gains(inv, self.columns, self.local, mask)[mask]
            best = bounds[mask].max()
            other = active & ~mask & (bounds >= best - 1e-9 * abs(current + best))
            if other.any():
                bounds[other] = gains(inv, self.columns, self.local, other)[other]
            best = bounds[active].max()
            tie = np.flatnonzero(active & (best - bounds < 1e-9 * max(abs(current + best), 1e-15)))
            i = tie[0]
            if len(tie) > 1:
                keep = np.flatnonzero(~active)
                i = winner({j: scores(self.matrix(np.r_[keep, j]).toarray()) for j in tie})
            active[i] = False
            current += bounds[i]
            cols = self.columns[i]
            V = inv[:, cols] @ self.local[i].T
            L = np.linalg.cholesky(np.eye(2) + self.local[i] @ V[cols])
            update(inv, np.ascontiguousarray(V @ np.linalg.inv(L).T))
        return tuple(np.flatnonzero(~active).tolist())

    def uniform(self, b):
        self.check(b)
        times = self.d.time_s[self.d.pose]
        first = np.array([g[0] for g in self.groups])
        chosen = first.tolist()
        distance = abs(times - times[first[self.d.cone]])
        distance[first] = -1
        while len(chosen) < b:
            for g in self.groups:
                i = g[np.argmax(distance[g])]
                if distance[i] < 0:
                    continue
                chosen.append(int(i))
                distance[g] = np.minimum(distance[g], abs(times[g] - times[i]))
                distance[i] = -1
                if len(chosen) == b:
                    break
        return tuple(sorted(chosen))

    def objective(self, z):
        H = self.weighted(z).toarray()
        C = cho_factor(H)
        inv = cho_solve(C, np.eye(len(H)))
        local = inv[self.columns[:, :, None], self.columns[:, None, :]]
        gradient = ((self.local @ local) * self.local).sum(axis=(1, 2))
        return float(2 * np.log(C[0].diagonal()).sum()), gradient

    def bound(self, b, tolerance=0.02, limit=100):
        """Spectral SQP with Clarabel, Armijo search and independent tangent certificate."""
        import clarabel

        self.check(b)
        group = sparse.csc_matrix(
            (np.ones(self.k), (self.d.cone, np.arange(self.k))), shape=(self.d.count, self.k)
        )
        eye = sparse.eye(self.k, format="csc")
        A = sparse.vstack([np.ones((1, self.k)), -group, eye, -eye], format="csc")
        rhs = np.r_[b, -np.ones(self.d.count), np.ones(self.k), np.zeros(self.k)]
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(len(rhs) - 1)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        start = 1 / np.bincount(self.d.cone)[self.d.cone]
        z = start + (1 - start) * (b - self.d.count) / max(1, self.k - self.d.count)
        f, g = self.objective(z)
        scale = max(g)
        history = []
        for step in range(limit + 1):
            support = list(self.repair(g, b))
            gap = float(sum(g[support]) - g @ z)
            history.append([f, gap])
            if gap <= tolerance or step == limit:
                break
            qp = clarabel.DefaultSolver(eye * scale, -g - scale * z, A, rhs, cones, settings)
            out = qp.solve()
            if str(out.status) not in ("Solved", "AlmostSolved"):
                raise RuntimeError(str(out.status))
            delta = np.array(out.x) - z
            for _ in range(35):
                trial = z + delta
                value = logdet(self.weighted(trial))
                if value >= f + 1e-4 * g @ delta - 1e-9:
                    break
                delta *= 0.5
            else:
                raise ArithmeticError("SQP line search failed")
            z = trial
            f, grad = self.objective(z)
            scale = np.clip((g - grad) @ delta / max(delta @ delta, 1e-20), 1e-6, 1e4)
            g = grad
        violation = max(0.0, abs(z.sum() - b), -min(z), max(z) - 1, 1 - min(group @ z))
        if violation > 1e-6:
            raise ArithmeticError("infeasible relaxation")
        # Exact linear support: one mandatory best per cone plus remaining largest.
        optional = np.delete(g, [a[np.argmax(g[a])] for a in self.groups])
        price = float(np.sort(optional)[::-1][b - self.d.count]) if b < self.k else None
        return self.repair(z, b), dict(
            upper=f + gap,
            gap=gap,
            steps=step,
            price=price,
            violation=float(violation),
            gradient=g.tolist(),
            weights=z.tolist(),
            history=history,
        )

    def rank_population(self, pop):
        values = {ids: logdet(self.matrix(ids)) for ids in set(pop)}
        ranked = []
        while values:
            best = max(values.values())
            tied = [key for key, v in values.items() if best - v < 1e-9 * max(1e-15, abs(best))]
            key = (
                tied[0]
                if len(tied) == 1
                else winner({k: scores(self.matrix(k).toarray()) for k in tied})
            )
            ranked.append(key)
            del values[key]
        return ranked
