from itertools import combinations

import numpy as np
from scipy.optimize import minimize

from .core import linearize


def scores(H):
    eig = np.linalg.eigvalsh(H)
    if eig[0] <= 0:
        raise ValueError("nonpositive information")
    return [float(np.log(eig).sum()), float((1 / eig).sum()), float(eig[0])]


def near(a, b):
    return abs(a - b) < 1e-9 * max(abs(a), abs(b), 1e-15)


def winner(table):
    best = max(value[0] for value in table.values())
    return min(
        (key for key, v in table.items() if near(v[0], best)),
        key=lambda key: (-table[key][2], table[key][1], key),
    )


class Design:
    def __init__(self, d, x):
        self.d = d
        self.k = len(d.obs)
        self.groups = [np.flatnonzero(d.cone == j) for j in range(d.count)]
        if any(not len(g) for g in self.groups):
            raise ValueError("uncovered")
        J = linearize(d, x)[1].toarray()
        cut = 3 * (len(d.time_s) - 1)
        self.base = J[:cut].T @ J[:cut]
        self.U = J[cut:].reshape(self.k, 2, -1)
        self.blocks = self.U.transpose(0, 2, 1) @ self.U

    def check(self, b):
        if not self.d.count <= b <= self.k:
            raise ValueError("infeasible budget")

    def matrix(self, ids):
        ids = list(ids)
        if (
            len(set(ids)) != len(ids)
            or any(i < 0 or i >= self.k for i in ids)
            or len(set(self.d.cone[ids])) != self.d.count
        ):
            raise ValueError("invalid selection")
        return self.base + self.blocks[ids].sum(axis=0)

    def exact(self, b):
        self.check(b)
        return {
            ids: scores(self.matrix(ids))
            for ids in combinations(range(self.k), b)
            if len(set(self.d.cone[list(ids)])) == self.d.count
        }

    def repair(self, w, b):
        self.check(b)
        order = np.argsort(-np.asarray(w, float), kind="stable")
        keep = set()
        seen = set()
        for i in order:
            if self.d.cone[i] not in seen:
                keep.add(int(i))
                seen.add(self.d.cone[i])
        for i in order:
            if len(keep) == b:
                break
            keep.add(int(i))
        return tuple(sorted(keep))

    def baseline(self, b, rng, uniform):
        self.check(b)
        groups = [g[np.argsort(self.d.pose[g], kind="stable")] for g in self.groups]
        if not uniform:
            keep = [int(rng.choice(g)) for g in groups]
            rest = np.setdiff1d(np.arange(self.k), keep)
            return tuple(sorted(keep + rng.choice(rest, b - len(keep), replace=False).tolist()))
        keep = [int(g[0]) for g in groups]
        t = self.d.time_s[self.d.pose]
        while len(keep) < b:
            for g in groups:
                rest = set(g) - set(keep)
                if rest and len(keep) < b:
                    chosen = list(set(g) & set(keep))
                    keep.append(int(min(rest, key=lambda i: (-min(abs(t[i] - t[chosen])), i))))
        return tuple(sorted(keep))

    def greedy(self, b):
        self.check(b)
        ids = self.baseline(self.d.count, None, True)
        H = self.matrix(ids)
        inv = np.linalg.inv(H)
        bounds = {i: np.inf for i in range(self.k) if i not in ids}
        while len(ids) < b:
            current = np.linalg.slogdet(H)[1]
            best = -np.inf
            candidates = {}
            for i in sorted(bounds, key=lambda i: -bounds[i]):
                upper = current + bounds[i]
                if upper < best and not near(upper, best):
                    break
                U = self.U[i]
                bounds[i] = np.linalg.slogdet(np.eye(2) + U @ inv @ U.T)[1]
                value = current + bounds[i]
                best = max(value, best)
                candidates[i] = value
            tied = {i: scores(H + self.blocks[i]) for i, v in candidates.items() if near(v, best)}
            i = winner(tied)
            V = inv @ self.U[i].T
            inv -= V @ np.linalg.solve(np.eye(2) + self.U[i] @ V, V.T)
            H += self.blocks[i]
            ids = tuple(sorted((*ids, i)))
            del bounds[i]
        return ids

    def rank_population(self, pop):
        table = {ids: scores(self.matrix(ids)) for ids in pop}
        ordered = []
        while table:
            key = winner(table)
            ordered.append(key)
            del table[key]
        return ordered

    def genetic(self, b, rng):
        pop = [self.baseline(b, rng, False) for _ in range(12)]

        for _ in range(10):
            parents = self.rank_population(pop)[:6]
            pop = parents[:2]
            while len(pop) < 12:
                a, c = rng.integers(len(parents), size=2)
                mask = np.where(
                    rng.random(self.k) < 0.5,
                    np.isin(np.arange(self.k), parents[a]),
                    np.isin(np.arange(self.k), parents[c]),
                )
                mask ^= rng.random(self.k) < 1 / self.k
                pop.append(self.repair(mask, b))
        return self.rank_population(pop)[0]

    def relax(self, b, solver, equilibrate=True):
        import cvxpy as cp

        self.check(b)
        A = (np.arange(self.d.count)[:, None] == self.d.cone).astype(float)
        # Congruence with full information improves conditioning; restore log determinant.
        full = self.matrix(range(self.k))
        T = np.linalg.inv(np.linalg.cholesky(full))
        base = T @ self.base @ T.T
        blocks = T @ self.blocks @ T.T
        offset = np.linalg.slogdet(full)[1]

        def objective(z):
            H = base + np.einsum("i,ijk->jk", z, blocks)
            return -np.linalg.slogdet(H)[1], -np.einsum("ij,kji->k", np.linalg.inv(H), blocks)

        if solver == "SQP":
            from scipy.optimize import LinearConstraint

            start = (1 / A.sum(axis=1)) @ A
            if self.k > self.d.count:
                start += (1 - start) * (b - self.d.count) / (self.k - self.d.count)
            res = minimize(
                objective,
                start,
                method="SLSQP",
                jac=True,
                bounds=[(0, 1)] * self.k,
                constraints=[
                    LinearConstraint(A, 1, np.inf),
                    LinearConstraint(np.ones(self.k), b, b),
                ],
                options={"ftol": 1e-11, "maxiter": 300},
            )
            z = res.x
            status = res.message
            if not res.success:
                raise RuntimeError(status)
        else:
            x = cp.Variable(self.k)
            H = base + sum(x[i] * blocks[i] for i in range(self.k))
            prob = cp.Problem(
                cp.Maximize(cp.log_det(H)), [A @ x >= 1, cp.sum(x) == b, x >= 0, x <= 1]
            )
            prob.solve(
                solver="CLARABEL",
                equilibrate_enable=equilibrate,
                tol_gap_abs=1e-9,
                tol_gap_rel=1e-9,
                tol_feas=1e-9,
            )
            status = prob.status
            if x.value is None:
                raise RuntimeError(status)
            z = x.value
        f, g = objective(z)
        # Maximize the concave objective's tangent over the budget polytope.
        # Disjoint groups: take each group's best coefficient, then best remaining.
        tangent_ids = self.repair(-g, b)
        gap = float(g @ z - g[list(tangent_ids)].sum())
        violation = max(0.0, -min(z), max(z) - 1, 1 - min(A @ z), abs(sum(z) - b))
        return self.repair(z, b), dict(
            status=status,
            weights=z.tolist(),
            value=offset - f,
            upper=offset - f + gap,
            kkt_gap=gap,
            violation=float(violation),
            gradient=(-g).tolist(),
        )
