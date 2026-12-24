"""Observation reliability, reduced GraphSLAM objectives and solver comparisons."""

from dataclasses import dataclass
from warnings import catch_warnings, simplefilter

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.optimize import LinearConstraint, minimize
from scipy.sparse.linalg import MatrixRankWarning, spsolve
from scipy.special import expit

from .core import huber_terms, linearize, wrap

MODELS = ("M1", "M2", "M2b", "M3", "M4", "M4b", "M5")


@dataclass(frozen=True)
class Loss:
    model: str
    scale: np.ndarray

    @classmethod
    def prepare(cls, obs, model, *, phi0, epsilon, r0, gamma):
        if (
            model not in MODELS
            or not np.isfinite([phi0, epsilon, r0, gamma]).all()
            or not (phi0 > 0 and 0 < epsilon <= 1 and 1.5 < r0 < 20 and gamma > 0)
        ):
            raise ValueError("invalid trust settings")
        r = np.maximum(1.5, np.linalg.norm(obs, axis=1))
        if model == "M4b":
            w = 1 - (1 - epsilon) * np.clip((r - 1.5) / 18.5, 0, 1)
        elif model in ("M2b", "M3", "M5"):
            w = epsilon + (1 - epsilon) * expit(gamma * (r0 - r))
        else:
            w = np.ones_like(r)
        scale = phi0 * w if model in ("M4", "M4b", "M5") else w
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError("invalid observation scales")
        return cls(model, scale)

    def terms(self, r, cut):
        """Exact cost and block information weights, excluding odometry from IRLS."""
        if self.model in ("M2", "M2b"):
            return huber_terms(r, cut, 2.0 * np.sqrt(self.scale))
        q = np.sum(r[cut:].reshape(-1, 2) ** 2, axis=1)
        if self.model in ("M1", "M3"):
            factor = weights = self.scale
        else:
            factor = self.scale / (self.scale + q)
            weights = factor**2
        return float((r[:cut] @ r[:cut] + factor @ q) / 2), weights


def optimize_trust(d, x, model, params, method="LM", *, max_iter=240, tol=1e-9, trace=None):
    if method not in ("GN", "LM") or max_iter < 0 or not np.isfinite(tol) or tol <= 0:
        raise ValueError("invalid solver settings")
    if len(np.unique(d.cone)) != d.count:
        raise ValueError("uncovered landmark")
    loss = Loss.prepare(d.obs, model, **params)
    cut = 3 * len(d.odom)
    x = np.array(x, dtype=float, copy=True)
    if x.shape != (cut + 2 * d.count,) or not np.isfinite(x).all():
        raise ValueError("invalid state")
    yaw = slice(2, cut, 3)
    x[yaw] = wrap(x[yaw])
    damping = 1e-3 if method == "LM" else 0.0
    history = []
    rejected = 0
    reason = "limit"
    detail = "iteration_cap"
    for iteration in range(max_iter + 1):
        r, jac = linearize(d, x)
        cost, weights = loss.terms(r, cut)
        scale = np.r_[np.ones(cut), np.sqrt(weights).repeat(2)]
        j = jac.multiply(scale[:, None]).tocsr()
        h = (j.T @ j).tocsc()
        g = j.T @ (scale * r)
        if not (np.isfinite(cost) and np.isfinite(g).all() and np.isfinite(h.data).all()):
            reason, detail = "singular", "nonfinite_system"
            break
        diag = h.diagonal()
        a, b = diag[cut::2], diag[cut + 1 :: 2]
        c = h.diagonal(1)[cut::2]
        eig = (a + b - np.hypot(a - b, 2 * c)) / 2
        grad = float(np.linalg.norm(g, np.inf))
        row = dict(cost=cost, gradient=grad, damping=damping, landmark_min=eig.tolist())
        history.append(row)
        if trace is not None:
            trace(x)
        if grad < tol:
            reason = "gradient"
            break
        if iteration == max_iter:
            break
        system = h + sparse.diags(damping * np.maximum(diag, 1e-6))
        try:
            with catch_warnings():
                simplefilter("error", MatrixRankWarning)
                step = (
                    solve(system.toarray(), -g, assume_a="pos")
                    if len(x) < 100
                    else spsolve(system, -g)
                )
        except (np.linalg.LinAlgError, MatrixRankWarning):
            reason, detail = "singular", "factorization"
            break
        if not np.isfinite(step).all():
            reason, detail = "singular", "nonfinite_step"
            break
        row["step_inf"] = float(np.linalg.norm(step, np.inf))
        if damping < 1 and row["step_inf"] < tol:
            reason = "step"
            break
        trial = x + step
        if not np.isfinite(trial).all():
            reason, detail = "singular", "nonfinite_state"
            break
        trial[yaw] = wrap(trial[yaw])
        if method == "LM":
            value, _ = loss.terms(linearize(d, trial)[0], cut)
            if not np.isfinite(value):
                reason, detail = "singular", "nonfinite_trial"
                break
            row.update(trial=value, accepted=value < cost)
            if value >= cost:
                row["rejection"] = "equal" if value == cost else "increase"
                rejected += 1
                if damping >= 1e12:
                    detail = "damping_cap"
                    break
                damping = min(1e12, damping * 10)
                continue
            damping = max(1e-15, damping / 3)
        x = trial
    return x, dict(
        reason=reason,
        detail=detail if reason in ("limit", "singular") else None,
        iterations=iteration,
        rejected=rejected,
        history=history,
    )


def sqp_problem(d, x0, loss):
    """Explicit box constraints expose multipliers on small dense problems."""
    n, cut = len(x0), 3 * len(d.odom)
    gm = loss.model in ("M4", "M4b", "M5")
    phi = loss.scale

    def parts(x):
        r, j = linearize(d, x)
        q = (r[cut:].reshape(-1, 2) ** 2).sum(axis=1)
        return r, j, q, phi / (phi + q)

    def joint(z):
        r, j, q, _ = parts(z[:n])
        s = z[n:]
        if gm:
            f = (r[:cut] @ r[:cut] + q @ (s * s) + phi @ (1 - s) ** 2) / 2
            w = s * s
        else:
            f, w = loss.terms(r, cut)
        g = j.T @ np.r_[r[:cut], w.repeat(2) * r[cut:]]
        return (f, np.r_[g, s * q - phi * (1 - s)]) if gm else (f, g)

    def augment(x):
        return np.r_[x, parts(x)[3]] if gm else x

    return parts, joint, augment


def solve_box(joint, start, n, max_iter=240):
    box = [LinearConstraint(np.eye(len(start))[n:], 0, 1)] if len(start) > n else []
    return minimize(
        joint,
        start,
        jac=True,
        method="SLSQP",
        constraints=box,
        options={"ftol": 1e-13, "maxiter": max_iter},
    )


def optimize_sqp(d, x0, model, params, *, max_iter=240):
    n = len(x0)
    if n != 3 * len(d.odom) + 2 * d.count or len(np.unique(d.cone)) != d.count:
        raise ValueError("invalid or uncovered state")
    loss = Loss.prepare(d.obs, model, **params)
    parts, joint, augment = sqp_problem(d, x0, loss)
    start = augment(x0)
    sol = solve_box(joint, start, n, max_iter)
    x = sol.x[:n].copy()
    x[2 : 3 * len(d.odom) : 3] = wrap(x[2 : 3 * len(d.odom) : 3])
    info = dict(
        reason="success" if sol.success else "limit" if sol.status == 9 else "failed",
        detail=sol.message,
        iterations=sol.nit,
        dimension=len(start),
    )
    if not np.isfinite(sol.x).all():
        return x, info | dict(reason="singular", detail="nonfinite_state")
    s = sol.x[n:]
    value, grad = joint(sol.x)
    if not np.isfinite(value) or not np.isfinite(grad).all():
        return x, info | dict(reason="singular", detail="nonfinite_system")
    r, _, _, ideal = parts(x)
    reduced, w = loss.terms(r, 3 * len(d.odom))
    if len(s):
        if np.any((s < -1e-10) | (s > 1 + 1e-10)):
            info.update(reason="failed", detail="box_violation")
        w = s * s
        multipliers = getattr(sol, "multipliers", None)
        if (
            multipliers is not None
            and len(multipliers) == 2 * len(s)
            and np.isfinite(multipliers).all()
        ):
            lo, hi = np.split(multipliers, 2)
            info.update(
                lower=lo.tolist(),
                upper=hi.tolist(),
                stationarity=max(abs(grad[n:] - lo + hi)),
                complementarity=max(max(abs(lo * s)), max(abs(hi * (1 - s)))),
            )
        grad[n:] = s - np.clip(s - grad[n:], 0, 1)
        info.update(s=s.tolist(), s_gap=max(abs(s - ideal)))
    info.update(cost=value, reduced=reduced, projected_gradient=max(abs(grad)), weights=w.tolist())
    return x, info
