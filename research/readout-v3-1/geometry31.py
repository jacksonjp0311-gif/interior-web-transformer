"""Offline, answer-informed diagnostics. Never imported by a deployed reader."""
import hashlib
import math
import operator

import numpy as np
import torch


def interval(A, B, target, cap):
    """All b in [0, cap] for which torch.argmax(A + b*B) chooses target.

    Endpoints are fp64 estimates. A lower-ID competitor must be beaten
    strictly. Keep the binding rival, even for infeasible intervals.
    """
    A, B = (np.asarray(x, dtype=np.float64) for x in (A, B))
    y, cap = operator.index(target), float(cap)
    if (A.ndim != 1 or A.shape != B.shape or not 0 <= y < len(A)
            or not np.isfinite(A).all() or not np.isfinite(B).all()
            or not math.isfinite(cap) or cap < 0):
        raise ValueError("Invalid vocabulary lines or strength domain")
    c, d = A[y]-A, B[y]-B
    strict = np.arange(len(A)) < y
    flat = np.flatnonzero((d == 0) & ((c < 0) | ((c == 0) & strict)))
    root = np.divide(-c, d, where=d != 0, out=np.zeros_like(d))

    def bound(mask, lower):
        # argmax/min chooses the lowest ID when several constraints bind,
        # exactly the one enforcing a strict inequality if any does.
        j = int(np.argmax(np.where(mask, root, -np.inf)) if lower
                else np.argmin(np.where(mask, root, np.inf)))
        edge = 0. if lower else cap
        if not mask[j] or (root[j] < edge if lower else root[j] > edge):
            return edge, True, None
        return float(root[j]), j > y, j

    lo, lc, i = bound(d > 0, True)
    hi, hc, j = bound(d < 0, False)
    ok = not len(flat) and (lo < hi or (lo == hi and lc and hc))
    return dict(feasible=ok, lo=lo, hi=hi, lo_closed=lc, hi_closed=hc,
                lower_rival=i, upper_rival=j, flat_blocker=int(flat[0]) if len(flat) else None)


def contains(region, b):
    return bool(region["feasible"]
                and (b > region["lo"] or (region["lo_closed"] and b == region["lo"]))
                and (b < region["hi"] or (region["hi_closed"] and b == region["hi"])))


def project(rt, *matrices):
    """Compute W D x in fp64 without keeping a second full vocabulary head."""
    W = rt.head_weight
    X = torch.cat(matrices).double() * rt.base.output_norm.double()
    if X.ndim != 2 or X.shape[1] != W.shape[1]:
        raise ValueError("Expected batches of final residuals")
    out = torch.empty((len(X), len(W)), dtype=torch.float64)
    for start in range(0, len(W), 4096):
        rt.check_deadline()
        block = W[start:start+4096].double()
        torch.mm(X, block.T, out=out[:, start:start+len(block)])
    return out.split([len(x) for x in matrices])


TOLERANCE = .005
GRID = 64
LOSS_LIMIT = .25


def cap30(h, r):
    # Match controller30.Controller.forward, including its floor on read norm.
    return (4*h.norm(dim=1)/r.norm(dim=1).clamp_min(2048**.5)).clamp_max(16.)


def _probe(rt, h, r, target, A, B, alpha, background=None, z=None):
    """Validate the expansion against an ordinary full native-head forward."""
    if background is None:
        background = torch.ones_like(alpha)
    a, c = alpha[:, None], background[:, None]
    if z is None:
        z = c*h + a*r
    native = rt.head(z).double()
    exact = c.double()*h.double() + a.double()*r.double()
    den = (exact.square().mean(1, keepdim=True) + rt.base.config.eps).sqrt()
    predicted = (c.double()*A + a.double()*B)/den
    error = (native-predicted).abs().amax(1)
    if not torch.isfinite(error).all():
        raise ArithmeticError("Nonfinite validation")
    winner = native.argmax(1)
    forecast = predicted.argmax(1)
    ix = torch.arange(len(h))
    score = native[ix, target]
    nll = native.logsumexp(1)-score
    native[ix, target] = -torch.inf
    second, rivals = native.max(1)
    # If the winner differs, its predicted deficit cannot exceed twice the
    # maximum observed component error, even for exact ties.
    missed_by = predicted[ix, forecast]-predicted[ix, winner]
    rows = []
    for i in range(len(h)):
        rows.append(dict(winner=int(winner[i]), predicted=int(forecast[i]),
                         rival=int(rivals[i]), margin=float(score[i]-second[i]),
                         error=float(error[i]), gain=float(a[i, 0])/float(c[i, 0]),
                         alpha=float(a[i, 0]), background=float(c[i, 0]), nll=float(nll[i]),
                         near_tie=bool(abs(score[i]-second[i]) <= 2*error[i]+1e-10),
                         missed_by=float(missed_by[i])))
    return rows


def _record(row, probe):
    row["max_error"] = max(row["max_error"], probe["error"])
    row["checks"] += 1
    row["winner_disagreements"] += int(probe["predicted"] != probe["winner"])
    row["precision_ok"] &= (probe["error"] < TOLERANCE
                            and probe["missed_by"] <= 2*probe["error"]+1e-10)


def _runs(mask):
    """Closed integer grid-index runs. Never interpolate a crossing."""
    edge = np.diff(np.r_[0, np.asarray(mask, dtype=np.int8), 0])
    return [[int(i), int(j-1)] for i, j in
            zip(np.flatnonzero(edge == 1), np.flatnonzero(edge == -1), strict=True)]


def _sweep(rt, h, r, target, A, B, caps, prose, prose_target, C, rows):
    # Prose uses exactly the scalar tested for recall, without re-clipping.
    local = cap30(prose, r)
    for i, row in enumerate(rows):
        row["sweep"] = dict(prose_target=int(prose_target[i]), prose_cap=float(local[i]),
                            wins=[], excess=[], extra={})
    for k in range(GRID+1):
        gain = caps*(k/GRID)
        query = _probe(rt, h, r, target, A, B, gain)
        language = _probe(rt, prose, r, prose_target, C, B, gain)
        for row, q, p in zip(rows, query, language, strict=True):
            _record(row, q)
            _record(row, p)
            s = row["sweep"]
            if k == 0:
                s["base"] = p["nll"]
            s["excess"].append(p["nll"]-s["base"])
            s["wins"].append(q["winner"] == row["target"])
    # Additional, answer-informed probes have no role in the aggregate grid.
    for name in ("observed", "witness", "lo", "hi"):
        keys = [row.get(name) or row["boundaries"].get(name) for row in rows]
        if not any(keys):
            continue
        gain = h.new_tensor([q["gain"] if q else 0. for q in keys])
        for row, q, p in zip(rows, keys, _probe(rt, prose, r, prose_target, C, B, gain), strict=True):
            if q is None:
                continue
            _record(row, p)
            s = row["sweep"]
            delta = p["nll"]-s["base"]
            s["extra"][name] = dict(gain=p["gain"], excess=delta,
                                    overlap=q["winner"] == row["target"] and delta <= LOSS_LIMIT)
    for row in rows:
        s = row["sweep"]
        keep = np.asarray(s["excess"]) <= LOSS_LIMIT
        s["preserve_runs"] = _runs(keep)
        s["overlap_runs"] = _runs(keep & s["wins"])
        diff = np.diff(s["excess"])
        s["nonmonotone"] = bool((diff > 1e-5).any() and (diff < -1e-5).any())


@torch.no_grad()
def audit(rt, reader, h, raw, target, b, prose=None, prose_target=None):
    """Diagnose a batch after generation. Never return an inference policy."""
    if (h.shape != raw.shape or h.ndim != 2 or h.dtype != torch.float32
            or raw.dtype != h.dtype or not 0 < len(h) <= getattr(rt, "max_batch", 32)
            or (prose is None) != (prose_target is None)):
        raise ValueError("Expected aligned fp32 rows within the native batch limit")
    target, b = torch.as_tensor(target).view(-1), torch.as_tensor(b, dtype=h.dtype).view(-1)
    caps = cap30(h, raw)
    if (len(target) != len(h) or len(b) != len(h) or not torch.isfinite(b).all()
            or (b < 0).any() or (b > caps).any() or not (h.norm(dim=1) > 0).all()):
        raise ValueError("Invalid gain, target count or residual norm")
    if prose is not None:
        prose_target = torch.as_tensor(prose_target).view(-1)
        if (prose.shape != h.shape or prose.dtype != h.dtype or len(prose_target) != len(h)
                or prose_target.dtype != torch.long or (prose_target < 0).any()
                or (prose_target >= len(rt.head_weight)).any()):
            raise ValueError("Invalid paired language inputs")
    A, B, *extra = project(rt, h, raw, *([] if prose is None else [prose]))
    z, alpha, background = reader.blend(raw, h)
    if not (background > 0).all():
        raise ArithmeticError("Historical blend has no finite positive background")
    ratio = (z-h).double().norm(dim=1)/h.double().norm(dim=1)
    raw_winners = rt.head(raw).argmax(1)
    rows = []
    for i in range(len(h)):
        region = interval(A[i], B[i], target[i], caps[i])
        rows.append(dict(target=int(target[i]), vocabulary=A.shape[1], cap=float(caps[i]), b=float(b[i]),
                         raw_winner=int(raw_winners[i]), direction_correct=bool(raw_winners[i] == target[i]),
                         v26_displacement_ratio=float(ratio[i]), v26_radius_ok=bool(ratio[i] <= 4+1e-5),
                         region=region, boundaries={}, witness=None, max_error=0., precision_ok=True,
                         checks=0, winner_disagreements=0))

    def measure(name, gains, *, legacy=False, edge=False, mask=None):
        probes = _probe(rt, h, raw, target, A, B, gains,
                        background.flatten() if legacy else None, z if legacy else None)
        for i, (row, p) in enumerate(zip(rows, probes, strict=True)):
            if mask is not None and not mask[i]:
                continue
            _record(row, p)
            (row["boundaries"] if edge else row)[name] = p

    measure("observed", b)
    measure("at_cap", caps)
    measure("v26", alpha.flatten(), legacy=True)
    valid = [row["region"]["feasible"] for row in rows]
    if any(valid):
        measure("witness", h.new_tensor([(v["lo"]+v["hi"])/2 if v["feasible"] else 0.
                                       for v in (row["region"] for row in rows)]), mask=valid)
        for name, field in (("lo", "lower_rival"), ("hi", "upper_rival")):
            use = [ok and row["region"][field] is not None for ok, row in zip(valid, rows, strict=True)]
            if not any(use):
                continue
            edge = h.new_tensor([row["region"][name] if ok else 0.
                                 for ok, row in zip(use, rows, strict=True)])
            for suffix, point in (("", edge), ("_minus", torch.nextafter(edge, torch.full_like(edge, -torch.inf))),
                                  ("_plus", torch.nextafter(edge, torch.full_like(edge, torch.inf)))):
                measure(name+suffix, point.clamp_min(0).minimum(caps), edge=True, mask=use)
    for i, row in enumerate(rows):
        v = row["region"]
        # Retain the limiting inequalities for replay without publishing a head.
        digest = hashlib.sha256()
        for line in (A[i], B[i]):
            digest.update(line.numpy().astype("<f8", copy=False).tobytes())
        row["projection_sha256"] = digest.hexdigest()
        rivals = {v["lower_rival"], v["upper_rival"], v["flat_blocker"],
                  row["observed"]["rival"], row["v26"]["rival"], row["at_cap"]["rival"]}
        y = row["target"]
        row["support"] = [[j, float(A[i, y]-A[i, j]), float(B[i, y]-B[i, j])]
                          for j in sorted(rivals-{None})]
        row["below_window"] = v["feasible"] and (row["b"] < v["lo"]
                               or (row["b"] == v["lo"] and not v["lo_closed"]))
        row["rescue"] = (row["observed"]["winner"] != row["target"]
                         and any(p and p["gain"] > row["b"] and p["winner"] == row["target"]
                                 for p in (row["witness"], row["at_cap"])))
    if prose is not None:
        _sweep(rt, h, raw, target, A, B, caps, prose, prose_target, extra[0], rows)
    return rows


def summarize(rows):
    """One fit only. Resample whole independent query/prose pairs across the grid."""
    n = len(rows)
    if n != 12:
        raise ValueError("Expected 12 independent development pairs for one fit")
    delta = np.array([r["sweep"]["excess"] for r in rows])
    wins = np.array([r["sweep"]["wins"] for r in rows])
    if delta.shape != (n, GRID+1) or wins.shape != delta.shape or not np.isfinite(delta).all():
        raise ValueError("Incomplete grid")
    draws = np.random.default_rng(31055).integers(0, n, (10000, n))
    lo, hi = np.quantile(delta[draws].mean(1), [.025, .975], axis=0)
    count = wins.sum(0)
    recall, keep = 10*count >= 9*n, hi <= LOSS_LIMIT
    points = [dict(index=k, fraction=k/GRID, hits=int(count[k]), mean=float(delta[:, k].mean()),
                   lower=float(lo[k]), upper=float(hi[k]),
                   over_prose_cap=sum(float(np.float32(r["cap"]*(k/GRID))) > r["sweep"]["prose_cap"]
                                      for r in rows))
              for k in range(GRID+1)]
    return dict(n=n, points=points, recall_runs=_runs(recall), preservation_runs=_runs(keep),
                overlap_runs=_runs(recall & keep), overlap=bool((recall & keep).any()),
                nonmonotone_pairs=sum(r["sweep"]["nonmonotone"] for r in rows),
                pairs_with_overlap=sum(bool(r["sweep"]["overlap_runs"]) for r in rows))
