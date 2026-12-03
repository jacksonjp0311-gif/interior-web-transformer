"""Positive native-logit feasibility in a fixed read basis. No model or dataset access."""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "expression-v2-2"))
from geometry22 import optimizer

WIDTHS = (4, 8, 16, 32)
KAPPA = 1.
BOX = 8.
RADIUS = 4.
TRUST_MIN = .05
BUFFER = .005
CUT_ROUNDS = 12
RIVALS_PER_CUT = 12
INNER_ITERS = 80


def factors(h, basis, eps):
    h = np.asarray(h, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    if h.ndim != 1 or basis.ndim != 2 or len(h) != len(basis) or eps <= 0 or not np.isfinite(eps):
        raise ValueError("Expected a residual vector, basis columns and positive RMS epsilon")
    if not np.isfinite(h).all() or not np.isfinite(basis).all() or np.linalg.norm(h) == 0:
        raise ValueError("Invalid reset or read basis")
    scale = np.sqrt(h @ h + len(h) * eps)
    # QR keeps the actual norm in rank deficient bases, including identical columns.
    upper = np.linalg.qr(np.column_stack((h, basis)) / scale, mode="r")
    epsilon_row = np.zeros(upper.shape[1])
    epsilon_row[0] = np.sqrt(len(h) * eps) / scale
    residual = np.vstack((upper, epsilon_row))
    displacement = np.linalg.qr(basis / np.linalg.norm(h), mode="r")
    trust = (h @ basis) / (h @ h)
    return residual, displacement, trust


def boundary(c, F, Q, trust):
    return (float(np.linalg.norm(F @ np.r_[1., c])),
            float(np.linalg.norm(Q @ c)), float(1 + trust @ c))


def differences(table, target, c):
    scores = table[:, 0] + np.einsum("ij,j->i", table[:, 1:len(c)+1], c, optimize=False)
    out = scores[target] - scores
    out[target] = np.inf
    return out


def nearest(d):
    n = min(RIVALS_PER_CUT, len(d)-1)
    return np.sort(np.argpartition(d, n-1)[:n])


def solve(table, target, F, Q, trust, start=None, deadline=None, rounds=CUT_ROUNDS):
    """Find a witness by separating the full vocabulary. A local solver failure is unresolved."""
    optimizer()  # Also discovers an existing local SciPy in the worker's base interpreter.
    from scipy.optimize import minimize

    k = len(trust)
    if table.ndim != 2 or table.shape[1] < k+1 or len(table) < 2 or not 0 <= target < len(table):
        raise ValueError("Invalid vocabulary table")
    if F.shape[1] != k+1 or Q.shape[1] != k or not np.isfinite(table[target, :k+1]).all():
        raise ValueError("Mismatched geometry factors")
    aim = KAPPA + BUFFER
    c = np.zeros(k) if start is None else np.asarray(start, dtype=np.float64).copy()
    if c.shape != (k,) or not np.isfinite(c).all():
        raise ValueError("Invalid warm start")
    c = np.clip(c, -BOX, BOX)
    scale = min(1., RADIUS / max(np.linalg.norm(Q @ c), 1e-100))
    if trust @ c < 0:
        scale = min(scale, (1-TRUST_MIN) / (-trust @ c))
    c *= scale

    support = set(nearest(differences(table, target, np.zeros(k))).tolist())
    best = None
    best_margin = -np.inf
    reason = "round_limit"
    statuses = []
    calls = 0
    for iteration in range(rounds + 1):
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Geometry subbudget expired")
        d = differences(table, target, c)
        if not np.isfinite(d[np.arange(len(d)) != target]).all():
            raise ValueError("Invalid projected logits")
        den, dose, align = boundary(c, F, Q, trust)
        rival = int(d.argmin())
        margin = float(d[rival] / den)
        valid = (np.abs(c).max() <= BOX + 1e-9 and dose <= RADIUS + 1e-8
                 and align >= TRUST_MIN - 1e-8 and den > 0 and np.isfinite(margin))
        if valid and margin > best_margin:
            best, best_margin = c.copy(), margin
        before = len(support)
        support.update(nearest(d).tolist())
        if valid and margin >= KAPPA + BUFFER/2:
            reason = "projected_witness"
            break
        if iteration == rounds:
            break
        if iteration and before == len(support) and statuses[-1] == 0:
            reason = "restricted_numerical_search_exhausted"
            break
        ids = np.asarray(sorted(support))
        cuts = table[target, :k+1] - table[ids, :k+1]
        b, G = cuts[:, 0], cuts[:, 1:]
        # The soft convex feasibility problem has a finite initial slack even when
        # current rivals cannot all be beaten. No nonpositive result certifies absence.
        def inequalities(x):
            C = x[:-1]
            n, p, a = boundary(C, F, Q, trust)
            return np.r_[b + G @ C - aim*n + x[-1], RADIUS*RADIUS - p*p, a - TRUST_MIN]

        def jacobian(x):
            C = x[:-1]
            y = F[:, 0] + F[:, 1:] @ C
            deriv = (y @ F[:, 1:]) / np.linalg.norm(y)
            return np.vstack((np.column_stack((G - aim*deriv, np.ones(len(b)))),
                              np.r_[-2*(Q @ C) @ Q, 0.], np.r_[trust, 0.]))

        def objective(x):
            return float(x[-1] + 1e-7 * (x[:-1] @ x[:-1]))

        slack = max(0., aim*den - d[rival]) + 1e-7
        res = minimize(objective, np.r_[c, slack], jac=lambda x: np.r_[2e-7*x[:-1], 1.],
                       method="SLSQP", bounds=[(-BOX, BOX)]*k + [(0., None)],
                       constraints=[dict(type="ineq", fun=inequalities, jac=jacobian)],
                       options={"ftol": 1e-9, "maxiter": INNER_ITERS})
        calls += 1
        statuses.append(int(res.status))
        if not np.isfinite(res.x).all():
            reason = "nonfinite_solver_output"
            break
        # Restore any small numerical drift in convex physical and trust constraints.
        c = np.clip(res.x[:-1], -BOX, BOX)
        dose = np.linalg.norm(Q @ c)
        multiplier = min(1., RADIUS / max(dose, 1e-100))
        if trust @ c < 0:
            multiplier = min(multiplier, (1-TRUST_MIN)/(-trust @ c))
        c = c * multiplier
    if best is None:
        raise ArithmeticError("The zero displacement is always a valid domain point")
    worst = int(np.argmin(differences(table, target, best)))
    support.update(nearest(differences(table, target, best)).tolist())
    return dict(coeff=best.tolist(), projected_margin=best_margin, rival=worst, search_reason=reason,
                solver_calls=calls, solver_statuses=statuses, support=sorted(support))
