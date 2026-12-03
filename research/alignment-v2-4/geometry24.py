"""Write-time native value directions. No query, history cache or target lookup at READ."""
from time import perf_counter

import numpy as np
import torch

CUT_SIZE = 12
MAX_ROUNDS = 12
MAX_INNER = 192
GAP_TOL = 1e-4
HEAD_TOL = 1e-3
MAX_BATCH = 32
BLOCK = 4096


def _ids(tokens, vocab):
    x = torch.as_tensor(tokens, device="cpu")
    if x.ndim != 1 or not len(x) or x.is_floating_point() or x.is_complex() or x.dtype == torch.bool:
        raise ValueError("Expected one or more observed integer token IDs")
    if x.min() < 0 or x.max() >= vocab:
        raise ValueError("Incoming value is outside the frozen vocabulary")
    return x.long()


def _bounded_unit(x):
    """Normalize in fp64, then cap the actual fp32 result, retaining zero for a zero input."""
    x = x.double()
    n = x.norm(dim=1, keepdim=True)
    v = (x / torch.where(n > 0, n, torch.ones_like(n))).float()
    over = v.double().norm(dim=1) > 1
    v[over] *= 1. - torch.finfo(torch.float32).eps
    return v


@torch.no_grad()
def row_directions(runtime, tokens):
    """Standalone B path. Only the rows present in the incoming batch are read."""
    ids = _ids(tokens, len(runtime.head_weight))
    return _bounded_unit(runtime.head_weight[ids].double() * runtime.base.output_norm.double())


def simplex(gram, initial):
    """Minimum norm in the convex hull of the restricted normalized differences.

    Project onto each active affine hull. A negative coordinate requires moving
    only to the first boundary. A violated reduced cost adds a new coordinate.
    All retained nonnegative simplex points give valid upper bounds, even if the
    finite active-set search stalls or a restricted Gram matrix is singular.
    """
    x = np.asarray(initial, dtype=np.float64).copy()
    n = len(x)
    if not np.isfinite(gram).all() or np.any(x < 0) or abs(x.sum()-1) > 1e-9:
        raise ValueError("Invalid finite simplex subproblem")
    active = x > 0
    for iteration in range(1, MAX_INNER+1):
        idx = np.flatnonzero(active)
        k = len(idx)
        system = np.ones((k+1, k+1))
        system[-1,-1] = 0
        system[:-1,:-1] = gram[np.ix_(idx,idx)]
        rhs = np.zeros(k+1)
        rhs[-1] = 1.
        try:
            affine = np.linalg.solve(system, rhs)[:-1]
        except np.linalg.LinAlgError:
            affine = np.linalg.lstsq(system, rhs, rcond=1e-12)[0][:-1]
        if not np.isfinite(affine).all() or abs(affine.sum()-1) > 1e-6:
            return x, iteration, False
        negative = affine < -1e-11
        if negative.any():
            old = x[idx]
            step = np.min(old[negative] / (old[negative]-affine[negative]))
            x[idx] = old + step * (affine-old)
            x[x < 1e-12] = 0
            x /= x.sum()
            active = x > 0
            continue
        x = np.zeros(n)
        x[idx] = np.maximum(affine, 0.)
        x /= x.sum()
        costs = gram @ x
        entering = int(np.argmin(costs))
        if x @ costs - costs[entering] <= 1e-10:
            return x, iteration, True
        if active[entering]:
            return x, iteration, False
        active[entering] = True
    return x, MAX_INNER, False


def _dual(target, rows, indices, warm, guard):
    """Solve the current cuts and return a checkable convex combination."""
    basis = target - rows[indices]
    basis /= basis.norm(dim=1, keepdim=True)
    gram = (basis @ basis.T).numpy()
    initial = np.asarray([warm.get(j, 0.) for j in indices])
    if not initial.any():
        initial[0] = 1.
    weights, count, optimal = simplex(gram, initial)
    v = torch.from_numpy(weights) @ basis
    upper = min(1., float(v.norm()) + guard)
    active = np.flatnonzero(weights > 0)
    support = {indices[i]:float(weights[i]) for i in active}
    # Publish pairwise cosines only, never the vocabulary rows or secret model tensors.
    matrix = gram[np.ix_(active,active)]
    packed = matrix[np.triu_indices(len(active))].round(12).tolist()
    receipt = {"upper":upper, "active_ids":list(support), "simplex_weights":list(support.values()),
               "active_gram":packed, "inner_solved":optimal}
    return v, support, receipt, count


class Geometry:
    """Frozen vocabulary geometry shared across streams. All observed-token work is call-local."""

    @torch.no_grad()
    def __init__(self, runtime):
        start = perf_counter()
        self.runtime = runtime
        head = runtime.head_weight
        if head.ndim != 2 or head.device.type != "cpu" or head.dtype != torch.float32 or len(head) < 2:
            raise ValueError("Expected the frozen CPU fp32 vocabulary head")
        if "output.bias" in getattr(getattr(runtime.base, "store", None), "shapes", {}):
            raise ValueError("Native geometry requires the registered bias-free head")
        self.rows = head.double()
        self.rows.mul_(runtime.base.output_norm.detach().double())
        self.norm2 = torch.cat([block.square().sum(1) for block in self.rows.split(BLOCK)])
        if not torch.isfinite(self.norm2).all() or runtime.base.config.eps <= 0:
            raise ValueError("Non-finite vocabulary or invalid normalization")
        self.guard = 32 * torch.finfo(torch.float64).eps * head.shape[1]
        self.shared_bytes = 8 * (self.rows.numel() + len(self.norm2))
        self.setup_seconds = perf_counter() - start
        self.calls = self.items = 0
        self.encode_seconds = self.diagnostic_seconds = 0.

    def resources(self):
        return dict(setup_seconds=self.setup_seconds, shared_bytes=self.shared_bytes,
                    calls=self.calls, observed_values=self.items, encode_seconds=self.encode_seconds,
                    diagnostic_seconds=self.diagnostic_seconds)

    def _distances(self, ids):
        """Recover tiny distances by direct subtraction, including exact duplicates."""
        targets = self.rows[ids]
        reference = self.norm2[ids,None] + self.norm2[None,:]
        distance2 = torch.addmm(reference, targets, self.rows.T, alpha=-2.)
        err = reference * self.guard
        ambiguous = distance2 <= 8 * err
        ambiguous[torch.arange(len(ids)),ids] = False
        for i, target in enumerate(targets):
            for idx in ambiguous[i].nonzero().flatten().split(BLOCK):
                if len(idx):
                    distance2[i,idx] = (target - self.rows[idx]).square().sum(1)
        distance2[torch.arange(len(ids)),ids] = 0
        duplicates = (distance2 == 0).sum(1) - 1
        raw = distance2.sqrt()
        conservative = (distance2 + err).sqrt()
        # Subtraction guard for the two dot products with a unit direction.
        uncertainty = self.guard * reference.sqrt()
        return raw, conservative, uncertainty, duplicates

    def _solve(self, ids, B, distance, duplicates):
        """Fully corrective cutting planes. Each GEMM scans every vocabulary rival."""
        best = B.clone()
        proposals = B.clone()
        n = len(ids)
        scores = [-float("inf")] * n
        info = [dict(rounds=0, iterations=0, upper=1., active_ids=[], simplex_weights=[],
                     active_gram=[], inner_solved=False, reason="round_limit") for _ in range(n)]
        cuts, warm = [set() for _ in ids], [{} for _ in ids]
        active = []
        for i,d in enumerate(duplicates):
            if d:
                info[i]["reason"] = "duplicate_row"
            else:
                active.append(i)
        for step in range(MAX_ROUNDS+1):
            if not active:
                break
            logits = proposals[active].double() @ self.rows.T
            gaps = logits[torch.arange(len(active)),ids[active],None] - logits
            gaps /= distance[active]
            gaps[torch.arange(len(active)),ids[active]] = torch.inf
            near, rivals = gaps.topk(min(CUT_SIZE,len(self.rows)-1), largest=False)
            following = []
            for loc,i in enumerate(active):
                current = info[i]
                value = float(near[loc,0])
                if value > scores[i]:
                    best[i] = proposals[i]
                    scores[i] = value
                if current["upper"] - scores[i] <= .95 * GAP_TOL:
                    current["reason"] = "small_gap"
                    continue
                if step == MAX_ROUNDS:
                    continue
                new = set(rivals[loc].tolist()) - cuts[i]
                if not new:
                    current["reason"] = "stalled_cuts"
                    continue
                cuts[i].update(new)
                current["rounds"] += 1
                try:
                    v, warm[i], dual, iterations = _dual(
                        self.rows[ids[i]], self.rows, sorted(cuts[i]), warm[i], self.guard)
                except (np.linalg.LinAlgError, FloatingPointError, ArithmeticError):
                    current["reason"] = "unresolved_numerical"
                    continue
                current["iterations"] += iterations
                if dual["upper"] <= current["upper"]:
                    current.update(dual)
                if not torch.isfinite(v).all() or float(v.norm()) <= self.guard:
                    current["reason"] = "unresolved_near_zero"
                    continue
                proposals[i] = _bounded_unit(v[None])[0]
                following.append(i)
            active = following
        return best, info

    def _verify(self, ids, vectors, metrics):
        distance, conservative, uncertainty, duplicates = metrics
        scores = vectors.double() @ self.rows.T
        rho = (vectors.double().square().mean(1) + self.runtime.base.config.eps).sqrt()
        native = self.runtime.head(vectors)
        if not torch.isfinite(scores).all() or not torch.isfinite(native).all():
            raise ArithmeticError("Non-finite verification scores")
        records = []
        for i,y in enumerate(ids.tolist()):
            z = native[i]
            maximum_error = float((scores[i] / rho[i] - z.double()).abs().max())
            win = int(z.argmax())
            target = float(z[y])
            bigger = z > target
            tied = z == target
            rank = 1 + int(bigger.sum()) + int(tied[:y].sum())
            contender = z.clone()
            contender[y] = -torch.inf
            rival = int(contender.argmax())
            numerator = scores[i,y] - scores[i]
            raw = numerator / distance[i]
            raw[distance[i] == 0] = torch.inf
            raw_min = float(raw.min()) if (distance[i] > 0).any() else 0.
            guarded = (numerator - uncertainty[i]) / conservative[i]
            guarded[distance[i] == 0] = torch.inf
            worst = int(guarded.argmin()) if (distance[i] > 0).any() else rival
            lower = float(guarded[worst]) if distance[i,worst] > 0 else 0.
            certified = bool(not duplicates[i] and lower > 0 and target > z[rival]
                             and win == y and maximum_error <= HEAD_TOL)
            # Summarize disjoint vocabulary blocks so replay can recompute the
            # global extrema, numerical checks and tie-aware rank independently.
            minima = guarded.split(BLOCK)
            blocks = []
            for b, values in enumerate(minima):
                lo = b * BLOCK
                hi = lo + len(values)
                local = contender[lo:hi]
                low = float(values.min())
                blocks.append([None if not np.isfinite(low) else low, int(bigger[lo:hi].sum()),
                               int(tied[lo:hi].sum()), int(tied[lo:min(y,hi)].sum()) if lo < y else 0,
                               None if not torch.isfinite(local.max()) else float(local.max()),
                               lo + int(local.argmax())])
            records.append(dict(gamma=lower if certified else 0., certified=certified,
                                min_normalized=raw_min, guarded_min=lower, gamma_rival=worst,
                                numerator=float(numerator[worst]), uncertainty=float(uncertainty[i,worst]),
                                distance_upper=float(conservative[i,worst]), duplicate_rows=int(duplicates[i]),
                                norm=float(vectors[i].double().norm()), winner=win, rank=rank, ties=int(tied.sum())-1,
                                target_logit=target, rival=rival, rival_logit=float(z[rival]),
                                native_margin=target-float(z[rival]), max_native_error=maximum_error, blocks=blocks))
        return records

    @torch.no_grad()
    def diagnose(self, tokens, directions):
        """Offline control diagnostics only. Directions are normalized before verification."""
        start = perf_counter()
        ids = _ids(tokens, len(self.rows))
        if directions.shape != (len(ids), self.rows.shape[1]) or not torch.isfinite(directions).all():
            raise ValueError("Invalid value directions")
        rows = []
        for tok, vec in zip(ids.split(MAX_BATCH), directions.split(MAX_BATCH), strict=True):
            rows.extend(self._verify(tok, _bounded_unit(vec), self._distances(tok)))
        self.diagnostic_seconds += perf_counter() - start
        return rows

    @torch.no_grad()
    def encode(self, tokens):
        """B and C directions for values actually present at STORE. C includes B as a fallback."""
        ids = _ids(tokens, len(self.rows))
        simple, robust, receipts = [], [], []
        for tok in ids.split(MAX_BATCH):
            start = perf_counter()
            B = row_directions(self.runtime, tok)
            after_b = perf_counter()
            metrics = self._distances(tok)
            C, dual = self._solve(tok, B, metrics[0], metrics[3])
            after_c = perf_counter()
            b_rows = self._verify(tok, B, metrics)
            c_rows = self._verify(tok, C, metrics)
            finish = perf_counter()
            self.calls += 1
            self.items += len(tok)
            self.encode_seconds += finish - start
            for i, y in enumerate(tok.tolist()):
                rec = c_rows[i]
                rec.update(dual[i])
                rec["gap"] = rec["upper"] - rec["gamma"]
                rec["converged"] = rec["certified"] and 0 <= rec["gap"] <= GAP_TOL
                rec["status"] = ("duplicate_row" if rec["duplicate_rows"] else
                                 "verified_optimum_tolerance" if rec["converged"] else
                                 "verified_lower_only" if rec["certified"] else "unresolved")
                receipts.append(dict(token=y, vocabulary=len(self.rows), width=self.rows.shape[1],
                                     B=b_rows[i], C=rec, batch=len(tok), batch_index=i,
                                     B_seconds=(after_b-start)/len(tok), solver_seconds=(after_c-after_b)/len(tok),
                                     verify_seconds=(finish-after_c)/len(tok), seconds=(finish-start)/len(tok)))
            simple.append(B)
            robust.append(C)
        return torch.cat(simple), torch.cat(robust), receipts
