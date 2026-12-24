"""Causal measurement consistency and fixed-cardinality observation design."""

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve

from .core import rotation
from .large import LargeDesign, gains, logdet, update


def risk(d, window=4.0, low=2.0, high=5.0, unknown=0.5):
    if window <= 0 or not 0 <= low < high or not 0 <= unknown <= 1:
        raise ValueError("risk settings")
    if np.any(np.diff(d.pose) < 0):
        raise ValueError("chronological rows required")
    rot = rotation(-d.odom[:, 2])
    s = np.r_[0, np.cumsum(np.linalg.norm(d.odom[:, :2], axis=1))]
    pairs = [[] for _ in d.obs]
    # Transport each past point and its covariance into successive body frames.
    by_frame = [{} for _ in s]
    for h, (i, j) in enumerate(zip(d.pose, d.cone, strict=True)):
        if j in by_frame[i]:
            raise ValueError("duplicate detection")
        by_frame[i][j] = h
    for h, (i, j) in enumerate(zip(d.pose, d.cone, strict=True)):
        y, P = d.obs[h], d.R[h]
        for f in range(i + 1, len(s)):
            if s[f] - s[i] > window:
                break
            A = rot[f - 1]
            y = A @ (y - d.odom[f - 1, :2])
            G = np.column_stack((-A, [y[1], -y[0]]))
            P = A @ P @ A.T + G @ d.Q[f - 1] @ G.T
            k = by_frame[f].get(j)
            if k is not None:
                e = d.obs[k] - y
                pairs[k].append(np.sqrt(e @ np.linalg.solve(P + d.R[k], e)))
    count = np.array(list(map(len, pairs)))
    m = np.array([np.median(p) if len(p) >= 3 else np.nan for p in pairs])
    obs = np.clip((m - low) / (high - low), 0, 1)
    frame = np.full(len(s), np.nan)
    for i, group in enumerate(by_frame):
        a = obs[list(group.values())]
        if np.isfinite(a).sum() >= 3:
            frame[i] = np.nanmedian(a)
    total = np.fmax(np.nan_to_num(obs, nan=unknown), frame[d.pose])
    return dict(count=count, median=m, individual=obs, frame=frame[d.pose], risk=total)


class Reliable(LargeDesign):
    def __init__(self, d, x, a, far=0.1, penalty=0.1, target=0.5):
        super().__init__(d, x)
        self.a = np.asarray(a, dtype=float)
        if (
            self.a.shape != (self.k,)
            or not np.all((self.a >= 0) & (self.a <= 1))
            or not 0 < target <= 1
            or min(far, penalty) < 0
        ):
            raise ValueError("design settings")
        self.w = (1 - self.a) * np.clip((d.obs[:, 0] - 1.5) / 18.5, 0, 1)
        self.far = far
        self.penalty = penalty
        self.target = target
        self.n = len(x)

    def consistency(self, b, *, spread=False):
        if not spread or b == self.d.count:
            return self.repair(-self.a, b)
        self.check(b)
        keep = list(self.consistency(self.d.count))
        rest = np.setdiff1d(np.arange(self.k), keep)
        order = rest[np.argsort(self.a[rest], kind="stable")]
        n = b - len(keep)
        cutoff = self.a[order[n - 1]]
        keep.extend(order[self.a[order] < cutoff])
        ties = order[self.a[order] == cutoff]
        ties = ties[np.argsort(self.d.pose[ties], kind="stable")]
        need = b - len(keep)
        keep.extend(ties[(2 * np.arange(need) + 1) * len(ties) // (2 * need)])
        return tuple(sorted(map(int, keep)))

    def deficit(self, c):
        return np.maximum(0, 1 - c / self.target) ** 2

    def score(self, ids):
        idx = list(ids)
        c = np.zeros(self.d.count)
        np.maximum.at(c, self.d.cone[idx], self.w[idx])
        return (
            logdet(self.matrix(idx)) / self.n
            - self.far * self.deficit(c).mean()
            - self.penalty * self.a[idx].mean()
        )

    def rank_population(self, pop):
        return sorted(set(pop), key=lambda ids: (-self.score(ids), ids))

    def greedy(self, b, lazy=True, safe=False, *, protect_start=False):
        self.check(b)
        L = self.d.count
        seed = self.consistency(L) if safe else self.baseline(L, None, True)
        if protect_start:
            seed = tuple(
                sorted(
                    int(g[0] if self.d.pose[g[0]] == 0 else g[np.argmin(self.a[g])])
                    for g in self.groups
                )
            )
        if b == L:
            return seed
        if b == self.k:
            return tuple(range(b))
        active = np.ones(self.k, bool)
        active[list(seed)] = False
        c = np.zeros(L)
        c[self.d.cone[list(seed)]] = self.w[list(seed)]
        inv = np.ascontiguousarray(
            cho_solve(cho_factor(self.matrix(seed).toarray()), np.eye(self.n))
        )
        bound = np.full(self.k, np.inf)
        for _ in range(b - L):
            old = c[self.d.cone]
            bonus = self.far / L * (self.deficit(old) - self.deficit(np.maximum(old, self.w)))
            bonus -= self.penalty / b * self.a
            avail = np.flatnonzero(active)
            mask = active.copy()
            if lazy and len(avail) > 16:
                mask &= bound >= np.partition(bound[avail], -16)[-16]
            bound[mask] = gains(inv, self.columns, self.local, mask)[mask] / self.n + bonus[mask]
            other = active & ~mask & (bound >= bound[mask].max() - 1e-10)
            if other.any():
                bound[other] = (
                    gains(inv, self.columns, self.local, other)[other] / self.n + bonus[other]
                )
            i = avail[np.flatnonzero(bound[avail] >= bound[avail].max() - 1e-11)[0]]
            active[i] = False
            j = self.d.cone[i]
            c[j] = max(c[j], self.w[i])
            cols = self.columns[i]
            V = inv[:, cols] @ self.local[i].T
            chol = np.linalg.cholesky(np.eye(2) + self.local[i] @ V[cols])
            update(inv, np.ascontiguousarray(V @ np.linalg.inv(chol).T))
        return tuple(np.flatnonzero(~active).tolist())

    def exchange(self, ids):
        """One best-improvement same-landmark swap per group, for micro graphs."""
        current = tuple(ids)
        for group in self.groups:
            chosen = set(current)
            candidates = [current]
            for old in chosen.intersection(group):
                for new in set(group) - chosen:
                    candidates.append(tuple(sorted(chosen - {old} | {int(new)})))
            current = max(candidates, key=self.score)
        return current

    def continuous(self, x, b):
        z, u = x[: self.k], x[self.k : self.k + self.d.count]
        f, g = self.objective(z)
        return (
            f / self.n - self.far * np.mean(u * u) - self.penalty * self.a @ z / b,
            np.r_[
                g / self.n - self.penalty * self.a / b, -2 * self.far * u / len(u), np.zeros(self.k)
            ],
        )

    def polytope(self, b):
        self.check(b)
        k, L = self.k, self.d.count
        group = sparse.csc_matrix((np.ones(k), (self.d.cone, np.arange(k))), shape=(L, k))
        identity = sparse.eye(k)
        A = sparse.bmat(
            [
                [np.ones((1, k)), None, None],
                [-group, None, None],
                [None, -sparse.eye(L), -group.multiply(self.w / self.target)],
                [-identity, None, identity],
                [None, None, group],
            ],
            format="csc",
        )
        eye = sparse.eye(2 * k + L, format="csc")
        A = sparse.vstack([A, eye, -eye], format="csc")
        rhs = np.r_[
            b, -np.ones(2 * L), np.zeros(k), np.ones(L), np.ones(2 * k + L), np.zeros(2 * k + L)
        ]
        v = 1 / np.bincount(self.d.cone)[self.d.cone]
        z = v + (1 - v) * (b - L) / max(1, k - L)
        return A, rhs, np.r_[z, np.ones(L), v]

    def slsqp(self, b):
        from scipy.optimize import LinearConstraint, minimize

        A, r, x = self.polytope(b)

        def obj(y):
            f, g = self.continuous(y, b)
            return -f, -g

        res = minimize(
            obj,
            x,
            jac=True,
            method="SLSQP",
            constraints=[LinearConstraint(A[:1], b, b), LinearConstraint(A[1:], -np.inf, r[1:])],
            options=dict(ftol=1e-11, maxiter=500),
        )
        if not res.success:
            raise RuntimeError(res.message)
        return -res.fun

    def certificate(self, b, limit=180, tol=1e-5):
        """Projected SQP. Bound via box-corrected dual of the tangent LP."""
        import clarabel as cl

        A, r, x = self.polytope(b)
        cones = [cl.ZeroConeT(1), cl.NonnegativeConeT(len(r) - 1)]
        settings = cl.DefaultSettings()
        settings.verbose = False
        settings.max_threads = 1
        settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10

        def solve(scale):
            P = sparse.eye(len(x), format="csc") * scale
            out = cl.DefaultSolver(P, -g - scale * x, A, r, cones, settings).solve()
            if str(out.status) not in ("Solved", "AlmostSolved"):
                raise ArithmeticError(str(out.status))
            return np.array(out.x), np.array(out.z)

        f, g = self.continuous(x, b)
        scale = max(abs(g))
        for step in range(limit + 1):
            _, dual = solve(0.0)
            dual[1:] = dual[1:].clip(min=0)
            residual = g - A.T @ dual
            gap = float(r @ dual + residual.clip(min=0).sum() - g @ x)
            if gap <= tol or step == limit:
                break
            dx = solve(scale)[0] - x
            for _ in range(40):
                y = x + dx
                value, grad = self.continuous(y, b)
                if value >= f + 1e-4 * g @ dx - 1e-12:
                    break
                dx *= 0.5
            else:
                raise ArithmeticError("line search")
            scale = np.clip((g - grad) @ dx / max(dx @ dx, 1e-24), 1e-7, 1e3)
            f, g, x = value, grad, y
        slack = r - A @ x
        violation = max(abs(slack[0]), -slack.min())
        stat = np.max(abs(residual))
        comp = np.max(abs(dual * slack))
        ok = violation < 1e-7 and stat < 1e-6 and comp < tol and -1e-7 <= gap <= tol
        return self.repair(x[: self.k], b), dict(
            value=f,
            upper=f + gap if ok else None,
            gap=gap,
            steps=step,
            primal=violation,
            stationarity=stat,
            complementarity=comp,
        )
