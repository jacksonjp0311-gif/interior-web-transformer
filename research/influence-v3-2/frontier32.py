"""Answer-informed development diagnostics. No calls from inference or selection."""
import hashlib
import math
import operator

import numpy as np
import paths32

LIMIT = .25
KEEP = math.exp(-LIMIT)
ALPHA = -math.expm1(-LIMIT)
SLACK = 1e-8


def _lines(c, d, y, cap, strict):
    """Intersect c_j + b d_j > 0 (or >= 0 for higher-ID rivals) with [0,cap]."""
    if (c.ndim != 1 or c.shape != d.shape or len(c) < 2 or not 0 <= y < len(c)
            or not np.isfinite(c).all() or not np.isfinite(d).all()
            or not np.isfinite(cap) or cap < 0):
        raise ValueError("Invalid vocabulary or strength")
    ids = np.arange(len(c))
    hard = (ids != y) if strict else (ids < y)
    flat = np.flatnonzero((d == 0) & ((c < 0) | ((c == 0) & hard)))
    roots = np.divide(-c, d, where=d != 0, out=np.zeros_like(c))

    def edge(lower):
        j = int(np.argmax(np.where(d > 0, roots, -np.inf)) if lower
                else np.argmin(np.where(d < 0, roots, np.inf)))
        if lower and (d[j] <= 0 or roots[j] < 0):
            return 0., True, None
        if not lower and (d[j] >= 0 or roots[j] > cap):
            return float(cap), True, None
        return float(roots[j]), not hard[j], j

    lo, lc, i = edge(True)
    hi, hc, j = edge(False)
    ok = not len(flat) and (lo < hi or (lo == hi and lc and hc))
    return dict(feasible=ok, lo=lo, hi=hi, lo_closed=lc, hi_closed=hc,
                lower_rival=i, upper_rival=j, flat_blocker=int(flat[0]) if len(flat) else None)


def _support(v):
    return {v[k] for k in ("lower_rival", "upper_rival", "flat_blocker")} - {None}


def _winner(q, y):
    rivals = q.copy()
    rivals[y] = -np.inf
    j = int(np.argmax(rivals))
    return dict(winner=int(np.argmax(q)), rival=j, margin=float(q[y]-q[j]))


def mixture(p, m, y):
    """Exact linear constraints on the supplied fp64 probabilities, up to roundoff."""
    p, m = (np.asarray(x, dtype=np.float64) for x in (p, m))
    y = operator.index(y)
    if (p.ndim != 1 or p.shape != m.shape or not 0 <= y < len(p)
            or not (p > 0).all() or (m < 0).any()
            or any(abs(float(t.sum())-1) > 1e-10 for t in (p, m))):
        raise ValueError("Expected normalized probabilities with positive baseline")
    c = p[y]-p
    d = (m[y]-m)-c
    strict = _lines(c, d, y, ALPHA, True)
    det = _lines(c, d, y, ALPHA, False)
    q = KEEP*p + ALPHA*m
    at_cap = _winner(q, y)
    excess = np.log(p)-np.log(q)
    t = int(np.argmax(excess))
    at_cap.update(worst_id=t, worst_excess=float(excess[t]))
    if at_cap["worst_excess"] > LIMIT+1e-10:
        raise ArithmeticError("Reference bound violated")
    # Best possible y margin if any distribution satisfying the floor is allowed.
    best = KEEP*p
    best[y] += ALPHA
    optimum = _winner(best, y)
    optimum.update(strict=optimum["margin"] > 0, deterministic=optimum["winner"] == y)
    rivals = _support(det) | _support(strict) | {at_cap["rival"], optimum["rival"], t}
    support = [[j, float(p[j]), float(m[j])] for j in sorted(rivals)]
    return dict(strict=strict, deterministic=det, cap=ALPHA, p_y=float(p[y]), m_y=float(m[y]),
                at_cap=at_cap, best_possible=optimum, support=support)


def certificate(A, B, logp, quadratic, lo, hi):
    """A lower bound on min_b max_i excess NLL, using the entire closed interval."""
    if not 0 <= lo <= hi:
        raise ValueError("Invalid interval")
    c, d, e = quadratic
    if min(c, e) < 0 or (c+2*d*lo+e*lo**2) <= 0:
        raise ValueError("Invalid RMS parameters")
    p = np.exp(logp)
    p /= p.sum()
    entropy = -float(np.sum(p*np.log(p)))
    u = np.sum(p*A)-A
    v = np.sum(p*B)-B
    # For a fixed i, the derivative has numerator (v*c-u*d)+(v*d-u*e)b.
    slope = v*d-u*e
    critical = np.divide(u*d-v*c, slope, out=np.full_like(u, lo), where=slope != 0)
    np.clip(critical, lo, hi, out=critical)

    def bound(b):
        return entropy + logp + (u+b*v)/np.sqrt(c+2*d*b+e*b*b)

    edges = np.stack([bound(lo), bound(hi), bound(critical)])
    limits = edges.min(axis=0)
    i = int(limits.argmax())
    j = int(edges[:, i].argmin())
    lower = float(limits[i])
    return dict(worst_id=i, lower=lower, min_at=float((lo, hi, critical[i])[j]),
                excluded=lower > LIMIT+SLACK, entropy=entropy, logp=float(logp[i]),
                u=float(u[i]), v=float(v[i]), quadratic=list(map(float, quadratic)),
                lo=float(lo), hi=float(hi))


def _digest(*arrays):
    sha = hashlib.sha256()
    for x in arrays:
        sha.update(np.asarray(x, dtype="<f8").tobytes())
    return sha.hexdigest()


def audit(rt, reader, h, raw, target):
    """Run after the development forward, using a frozen B_gate and actual head."""
    import torch
    import geometry31 as geo
    with torch.no_grad():
        return _audit(rt, reader, h, raw, target, torch, geo)


def _audit(rt, reader, h, raw, target, torch, geo):
    y = torch.as_tensor(target).reshape(-1)
    if (h.ndim != 2 or h.shape != raw.shape or len(y) != len(h) or y.dtype != torch.long
            or not 0 < len(h) <= getattr(rt, "max_batch", 32)
            or raw.dtype != torch.float32 or h.dtype != raw.dtype
            or (y < 0).any() or (y >= len(rt.head_weight)).any()):
        raise ValueError("Misaligned residuals or targets")
    z, a, back = reader.blend(raw, h)
    A, B = geo.project(rt, h, raw)
    cap = geo.cap30(h, raw)
    baseline = rt.head(h).double().log_softmax(1)
    reference = rt.head(z).double().log_softmax(1)
    if not (baseline.isfinite().all() and reference.isfinite().all() and (back > 0).all()):
        raise ArithmeticError("Invalid probability or blend")
    h64, r64 = h.double(), raw.double()
    C = h64.square().mean(1)+rt.base.config.eps
    D = (h64*r64).mean(1)
    E = r64.square().mean(1)
    rows = []
    for i in range(len(h)):
        t = int(y[i])
        p, m = baseline[i].exp().numpy(), reference[i].exp().numpy()
        ai, bi = A[i].numpy(), B[i].numpy()
        c, d = ai[t]-ai, bi[t]-bi
        reg = _lines(c, d, t, float(cap[i]), False)
        strict = _lines(c, d, t, float(cap[i]), True)
        support = [[j, float(c[j]), float(d[j])] for j in sorted(_support(reg) | _support(strict) | {_winner(p, t)['rival']})]
        proof = None
        if reg["feasible"]:
            proof = certificate(ai, bi, baseline[i].numpy(), (float(C[i]), float(D[i]), float(E[i])),
                                reg["lo"], reg["hi"])
        native = dict(region=reg, strict=strict, cap=float(cap[i]), support=support,
                      certificate=proof, witness=None)
        rows.append(dict(target=t, vocabulary=len(p), p_winner=int(p.argmax()), m_winner=int(m.argmax()),
                         mixture=mixture(p, m, t), native=native, precision_ok=True,
                         sha256=_digest(p, m, ai, bi)))

    def probe(name, gains, bg=None, actual=None):
        bg = torch.ones_like(gains) if bg is None else bg
        applied = bg[:,None]*h + gains[:,None]*raw if actual is None else actual
        logits = rt.head(applied).double()
        excess = baseline - logits.log_softmax(1)
        x = bg.double()[:,None]*h64 + gains.double()[:,None]*r64
        predicted = (bg.double()[:,None]*A + gains.double()[:,None]*B)
        predicted /= (x.square().mean(1, keepdim=True)+rt.base.config.eps).sqrt()
        err = (logits-predicted).abs().amax(1)
        for i, row in enumerate(rows):
            if name == "witness" and not row["native"]["region"]["feasible"]:
                continue
            q = _winner(logits[i].numpy(), row["target"])
            j = int(excess[i].argmax())
            deficit = float(predicted[i].max()-predicted[i, q["winner"]])
            row["precision_ok"] &= float(err[i]) < .005 and deficit <= 2*float(err[i])+1e-10
            q.update(alpha=float(gains[i]), background=float(bg[i]), worst_excess=float(excess[i,j]),
                     worst_id=j, predicted=int(predicted[i].argmax()), error=float(err[i]), deficit=deficit)
            row["native"][name] = q

    mid = [(r["lo"]+r["hi"])/2 if r["feasible"] else 0.
           for r in (x["native"]["region"] for x in rows)]
    probe("base", torch.zeros_like(cap))
    probe("witness", h.new_tensor(mid))
    probe("at_cap", cap)
    probe("v26", a.flatten(), back.flatten(), z)
    return rows

def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _interval_replay(lines, y, cap, saved, strict):
    """Check the recorded binding inequalities without claiming full projections."""
    order = sorted(set(lines) | {y})
    c, d = np.array([lines.get(k, (0., 0.)) for k in order], dtype=np.float64).T
    got = _lines(c, d, order.index(y), cap, strict)
    for field in ("lower_rival","upper_rival","flat_blocker"):
        if got[field] is not None:
            got[field] = order[got[field]]
    for key, value in got.items():
        if key in ("lo", "hi"):
            _require(math.isclose(saved[key], value, rel_tol=1e-12, abs_tol=1e-15),
                     "Invalid intersection endpoint")
        else:
            _require(saved[key] == value, "Invalid intersection or tie policy")


def _verify(row):
    y, n = row["target"], row["vocabulary"]
    mix, native = row["mixture"], row["native"]
    _require(0 <= y < n and len(bytes.fromhex(row["sha256"])) == 32, "Invalid target or hash")
    py, my = mix["p_y"], mix["m_y"]
    coeff = {j: (py-a, (my-b)-(py-a)) for j, a, b in mix["support"]}
    _require(mix["cap"] == ALPHA and 0 < py <= 1 and 0 <= my <= 1,
             "Invalid reference probabilities")
    actual = {j: (a, b) for j, a, b in mix["support"]}
    actual[y] = py, my
    ordered = sorted(actual)
    p, m = np.array([actual[j] for j in ordered]).T
    q = KEEP*p+ALPHA*m
    proof = KEEP*p
    proof[ordered.index(y)] += ALPHA
    for label, probs in (("at_cap",q),("best_possible",proof)):
        probe = _winner(probs,ordered.index(y))
        _require(ordered[probe["winner"]] == mix[label]["winner"] and
                 ordered[probe["rival"]] == mix[label]["rival"] and
                 math.isclose(probe["margin"],mix[label]["margin"],abs_tol=1e-14),
                 "Reference decision changed")
    j = ordered.index(mix["at_cap"]["worst_id"])
    _require(math.isclose(math.log(p[j])-math.log(q[j]),mix["at_cap"]["worst_excess"],abs_tol=1e-11)
             and mix["at_cap"]["worst_excess"] <= LIMIT+1e-10, "Reference loss bound")
    best = mix["best_possible"]
    _require(best["strict"] == (best["margin"] > 0) and best["deterministic"] == (y == best["winner"]),
             "Unrestricted floor check")
    for record, support, det in ((mix, coeff, "deterministic"),
                                 (native, {j:(a,b) for j,a,b in native["support"]}, "region")):
        _require(all(0 <= j < n for j in support), "Unknown support ID")
        _interval_replay(support, y, record["cap"], record["strict"], True)
        _interval_replay(support, y, record["cap"], record[det], False)
    reg = native["region"]
    cert = native["certificate"]
    _require(reg["feasible"] == (cert is not None) == (native["witness"] is not None), "Incomplete witness")
    if cert is not None:
        c, d, e = cert["quadratic"]
        u, v = cert["u"], cert["v"]
        lo, hi = reg["lo"], reg["hi"]
        _require((lo,hi) == (cert["lo"],cert["hi"]), "Certificate interval changed")
        points = [lo, hi]
        if v*d != u*e:
            turn = (u*d-v*c)/(v*d-u*e)
            if lo <= turn <= hi:
                points.append(turn)
        bound = min(cert["entropy"] + cert["logp"] + (u+x*v)/math.sqrt(c+2*d*x+e*x*x)
                    for x in points)
        _require(math.isclose(bound, cert["lower"],abs_tol=1e-9,rel_tol=1e-11)
                 and cert["excluded"] == (bound > LIMIT+SLACK), "Certificate mismatch")
    _require(row["p_winner"] == native["base"]["winner"] and
             row["m_winner"] == native["v26"]["winner"], "Unmatched reference distribution")
    probes = [native[k] for k in ("base", "at_cap", "v26", "witness") if native[k]]
    valid = all(0 <= x["error"] < .005 and 0 <= x["deficit"] <= 2*x["error"]+1e-10 for x in probes)
    _require(valid == row["precision_ok"], "Precision flag mismatch")


def summarize(rows):
    """Portable recount. Verify reported support, not unarchived vocabulary rows."""
    rows = list(rows)
    _require(len(rows) > 0, "Empty development set")
    for row in rows:
        _verify(row)
    def count(fn):
        return sum(bool(fn(row)) for row in rows)
    def excluded(row):
        n = row["native"]
        return not n["region"]["feasible"] or n["certificate"]["excluded"]
    def found(row):
        n = row["native"]
        return any(q and q["winner"] == row["target"] and q["worst_excess"] <= LIMIT
                   for q in (n["base"],n["witness"],n["at_cap"]))
    return dict(n=len(rows), precision_ok=all(r["precision_ok"] for r in rows),
                baseline_hits=count(lambda r:r["p_winner"]==r["target"]),
                v26_hits=count(lambda r:r["m_winner"]==r["target"]),
                mixture_strict=count(lambda r:r["mixture"]["strict"]["feasible"]),
                mixture_deterministic=count(lambda r:r["mixture"]["deterministic"]["feasible"]),
                mixture_cap_hits=count(lambda r:r["mixture"]["at_cap"]["winner"]==r["target"]),
                mixture_max_excess=max(r["mixture"]["at_cap"]["worst_excess"] for r in rows),
                any_distribution_strict=count(lambda r:r["mixture"]["best_possible"]["strict"]),
                any_distribution_deterministic=count(lambda r:r["mixture"]["best_possible"]["deterministic"]),
                native_winning_interval=count(lambda r:r["native"]["region"]["feasible"]),
                native_pointwise_excluded=count(excluded),
                native_pointwise_witness=count(found),
                native_unresolved=count(lambda r:not excluded(r) and not found(r)),
                v26_pointwise_hits=count(lambda r:r["m_winner"]==r["target"] and
                                            r["native"]["v26"]["worst_excess"] <= LIMIT))
