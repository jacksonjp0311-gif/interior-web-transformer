"""All-vocabulary rank geometry in a bounded fixed basis. All geometric arrays use fp64."""
import importlib.machinery
import importlib.util
import sys
import sysconfig
import time

import numpy as np

BOX = 8.0
RADIUS = 4.0
POSITIVE = 1e-5
GAP = 2e-5
ROBUST_GAP = .02
MAX_CUTS = 96


def optimizer():
    try:
        import scipy
    except ModuleNotFoundError as e:
        if e.name != "scipy":
            raise
        # A venv can use its own interpreter's locally installed SciPy wheel.
        base = sysconfig.get_path("purelib", vars={"base": sys.base_prefix, "platbase": sys.base_prefix})
        spec = importlib.machinery.PathFinder.find_spec("scipy", [base])
        if spec is None:
            raise ImportError("Install SciPy in the worker or its base interpreter") from e
        scipy = importlib.util.module_from_spec(spec)
        sys.modules["scipy"] = scipy
        spec.loader.exec_module(scipy)
    from scipy.optimize import linprog
    return linprog, scipy.__version__


def ray_interval(b, slope, ids, maximum, *, floor=0.0):
    """Strict affine inequalities b + alpha*slope > floor over the closed [0,maximum]."""
    b = np.asarray(b, dtype=np.float64) - floor
    s = np.asarray(slope, dtype=np.float64)
    ids = np.asarray(ids)
    if b.ndim != 1 or s.shape != b.shape or ids.shape != b.shape or not len(b):
        raise ValueError("Expected one intercept and slope per competitor")
    if not np.isfinite(b).all() or not np.isfinite(s).all() or not np.isfinite(maximum) or maximum < 0:
        raise ValueError("Invalid ray domain")
    lo, hi = 0., float(maximum)
    low_id = high_id = zero_id = None
    zero = np.flatnonzero((s == 0) & (b <= 0))
    if len(zero):
        zero_id = int(ids[zero[np.argmin(b[zero])]])
    # Never classify a small nonzero slope as zero. Extremely large roots
    # can only give an empty box or an irrelevant bound on this finite domain.
    with np.errstate(over="ignore", divide="ignore"):
        for lower, ix in ((True, np.flatnonzero(s > 0)), (False, np.flatnonzero(s < 0))):
            if len(ix):
                roots = -b[ix] / s[ix]
                k = int(roots.argmax() if lower else roots.argmin())
                root = float(roots[k])
                if lower and root >= lo:
                    lo, low_id = root, int(ids[ix[k]])
                if not lower and root <= hi:
                    hi, high_id = root, int(ids[ix[k]])
    singleton = lo == hi and low_id is None and high_id is None
    ok = zero_id is None and (lo < hi or singleton)
    witness = (lo / 2 + hi / 2) if ok else None
    # A strict low root is an infimum. Unsuffixed low/high fields also show
    # the strongest conflicting candidate bounds when the interval is empty.
    return {"strictly_feasible": bool(ok), "low": lo if np.isfinite(lo) else None,
            "high": hi if np.isfinite(hi) else None, "lower_competitor": low_id,
            "upper_competitor": high_id, "nonpositive_constant_competitor": zero_id,
            "lower_open": low_id is not None, "upper_open": high_id is not None,
            "width": hi-lo if ok else 0., "gain_infimum": lo if ok else None,
            "minimum_attained": ok and low_id is None, "witness_gain": witness}


def values(b, g, c):
    # Four-component affine scores. Avoid BLAS dispatch/oversubscription in the separator.
    return b + np.einsum("ij,j->i", g, c, optimize=False)


def _linprog(obj, rows, rhs, bounds):
    solve, _ = optimizer()
    return solve(obj, A_ub=np.asarray(rows), b_ub=np.asarray(rhs), bounds=bounds,
                 method="highs", options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})


def _norm_plane(normals, coord):
    length = np.linalg.norm(coord)
    if length == 0:
        return False
    n = coord / length
    if any(np.linalg.norm(n-x) < 1e-9 for x in normals):
        return False
    normals.append(n)
    return True


def _ready(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("Geometry subbudget expired")


def max_margin(b, g, gram_factor, ids, *, box=BOX, radius=RADIUS, deadline=None):
    """Return a primal bounded intervention and independent all-rival dual upper bound."""
    b = np.asarray(b, dtype=np.float64)
    g = np.asarray(g, dtype=np.float64)
    L = np.asarray(gram_factor, dtype=np.float64)
    ids = np.asarray(ids)
    if g.ndim != 2 or b.shape != (len(g),) or ids.shape != b.shape or L.ndim != 2 or L.shape[1] != g.shape[1]:
        raise ValueError("Mismatched intercept, basis or factor")
    if not len(b) or not g.shape[1] or not all(np.isfinite(x).all() for x in (b,g,L)) or min(box,radius) < 0:
        raise ValueError("Nonfinite or empty geometry")
    k = g.shape[1]
    cuts = [int(np.argmin(b))]
    normals = []
    best = np.zeros(k)
    lo = float(b.min())
    upper = float(b[cuts[0]] + box * np.abs(g[cuts[0]]).sum())
    cert = {"ids": [int(ids[cuts[0]])], "weights": [1.], "norm_dual": np.zeros(L.shape[0]).tolist()}
    reason = "iteration_limit"
    for step in range(1, MAX_CUTS+1):
        _ready(deadline)
        a = np.asarray(cuts)
        N = np.asarray(normals).reshape(-1,L.shape[0])
        rows = np.r_[np.c_[-g[a],np.ones(len(a))], np.c_[N @ L, np.zeros(len(N))]]
        rhs = np.r_[b[a], np.full(len(N), radius)]
        res = _linprog([0.]*k+[-1.], rows, rhs, [(-box,box)]*k+[(None,None)])
        if not res.success:
            reason = "solver_"+str(res.status)
            break
        c = np.clip(res.x[:k], -box, box)
        norm = np.linalg.norm(L @ c)
        physical = c * min(1.,radius/max(norm,1e-300))
        measured = values(b,g,physical)
        low = float(measured.min())
        if low > lo:
            best,lo=physical.copy(),low
        w = np.maximum(0., -res.ineqlin.marginals[:len(a)])
        weight_sum = float(w.sum())
        if weight_sum > 0:
            w /= weight_sum
            v = np.maximum(0.,-res.ineqlin.marginals[len(a):]) @ N / weight_sum
            candidate_upper = float(w @ b[a] + radius*np.linalg.norm(v)
                                    + box*np.abs(w @ g[a] - v @ L).sum())
            if candidate_upper <= upper:
                upper = candidate_upper
                active = w>0
                cert = {"ids":ids[a[active]].tolist(),"weights":w[active].tolist(),"norm_dual":v.tolist()}
        if upper-lo < -1e-7:
            raise ArithmeticError("Dual bound below feasible primal value")
        if upper-lo <= GAP:
            reason = "primal_dual_gap"
            break
        rival = int(values(b,g,c).argmin())
        add = rival not in cuts
        if add:
            cuts.append(rival)
        if norm > radius + 1e-11:
            add = _norm_plane(normals,L@c) or add
        if not add:
            reason = "no_new_cut"
            break
    return {"coeff":best.tolist(),"primal":lo,"upper":upper,"gap":max(0.,upper-lo),
            "norm_ratio":float(np.linalg.norm(L@best)), "weakest_competitor":int(ids[values(b,g,best).argmin()]),
            "dual":cert,"iterations":step,"stop":reason,
            "status":"positive_witness" if lo>POSITIVE else "infeasible_with_buffer" if upper < -POSITIVE else "near_boundary_or_unresolved"}


def min_norm(b,g,L,ids,max_solution, *,box=BOX,radius=RADIUS,deadline=None):
    """Minimum displacement norm for a positive buffered margin, with a primal-dual bracket."""
    b,g,L,ids = np.asarray(b),np.asarray(g),np.asarray(L),np.asarray(ids)
    known = np.asarray(max_solution["coeff"])
    safe = values(b,g,known)
    if safe.min() <= POSITIVE:
        return None
    target_margin = min(ROBUST_GAP, float(safe.min()) * .5)
    k = g.shape[1]
    cuts = [int(np.argmin(b))]
    normals = []
    best = known.copy()
    upper = float(np.linalg.norm(L@best))
    lower = 0.
    cert = {"ids":[],"weights":[],"norm_dual":np.zeros(L.shape[0]).tolist()}
    reason = "iteration_limit"
    for step in range(1,MAX_CUTS+1):
        _ready(deadline)
        a=np.asarray(cuts); N=np.asarray(normals).reshape(-1,L.shape[0])
        rows=np.r_[np.c_[-g[a],np.zeros(len(a))], np.c_[N@L,-np.ones(len(N))]]
        rhs=np.r_[b[a]-target_margin,np.zeros(len(N))]
        sol=_linprog([0.]*k+[1.],rows,rhs,[(-box,box)]*k+[(0.,radius)])
        if not sol.success:
            reason="solver_"+str(sol.status)
            break
        c=np.clip(sol.x[:k],-box,box)
        score=values(b,g,c)
        bad=score < target_margin
        weight=0. if not bad.any() else min(1.,float(np.max((target_margin-score[bad])/(safe[bad]-score[bad]))))
        feasible=(1.-weight)*c+weight*known
        cand=float(np.linalg.norm(L@feasible))
        if cand <= upper and values(b,g,feasible).min() >= target_margin-1e-9:
            best,upper=feasible,cand
        w=np.maximum(0.,-sol.ineqlin.marginals[:len(a)])
        v=np.maximum(0.,-sol.ineqlin.marginals[len(a):]) @ N
        v /= max(1.,float(np.linalg.norm(v)))
        candidate=float(w@(target_margin-b[a])-box*np.abs(v@L-w@g[a]).sum())
        if candidate>lower:
            lower=candidate; active=w>0
            cert={"ids":ids[a[active]].tolist(),"weights":w[active].tolist(),"norm_dual":v.tolist()}
        if lower-upper > 1e-7:
            raise ArithmeticError("Minimum norm lower bound exceeds feasible norm")
        if upper-lower<=GAP:
            reason="primal_dual_gap"
            break
        rival=int(score.argmin())
        add = rival not in cuts
        if add:cuts.append(rival)
        if np.linalg.norm(L@c)>sol.x[-1]+1e-11:
            add=_norm_plane(normals,L@c) or add
        if not add:
            reason="no_new_cut"
            break
    return {"coeff":best.tolist(),"norm_ratio":upper,"lower":lower,"gap":max(0.,upper-lower),
            "margin_target":target_margin,"actual_min_margin":float(values(b,g,best).min()),
            "dual":cert,"iterations":step,"stop":reason}
