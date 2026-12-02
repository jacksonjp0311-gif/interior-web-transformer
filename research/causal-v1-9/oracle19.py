"""Minimum Euclidean post-RMSNorm displacement to a target's native margin region.

This module operates on captured final normalized vectors. The target is privileged.
No vector produced by this module is passed to the packet memory or to a decoder.
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F


BLOCK = 4096
KAPPA = 1.0
FEASIBILITY_BUFFER = 1e-6
HEAD_ATOL = 1e-3
GAP_ABS = 1e-6
GAP_REL = 2e-4
MAX_ROUNDS = 32
MAX_CUTS = 128
CUTS_PER_ROUND = 8
MAX_SWEEPS = 1000


class DenseHead:
    """An affine vocabulary head. Both row selection and separation use these weights."""

    def __init__(self, weights, bias=None):
        self.weight = torch.as_tensor(weights).detach().cpu().contiguous()
        if self.weight.ndim != 2 or self.weight.shape[0] < 2 or not self.weight.is_floating_point():
            raise ValueError("Expected at least two floating-point vocabulary rows")
        self.bias = None if bias is None else torch.as_tensor(bias).detach().cpu().to(self.weight.dtype)
        if self.bias is not None and (self.bias.shape != self.weight.shape[:1] or not self.bias.isfinite().all()):
            raise ValueError("Invalid vocabulary bias")
        self.load_seconds = 0.0

    def score(self, vectors, dtype):
        """Use native float32 math or scan the same coefficients in float64."""
        vectors = vectors.to(dtype=dtype, device="cpu")
        pieces = []
        for lo in range(0, len(self.weight), BLOCK):
            hi = min(lo + BLOCK, len(self.weight))
            bias = None if self.bias is None else self.bias[lo:hi].to(dtype)
            pieces.append(F.linear(vectors, self.weight[lo:hi].to(dtype), bias))
        logits = torch.cat(pieces, dim=1)
        if not logits.isfinite().all():
            raise ValueError("Nonfinite affine-head logits")
        return logits

    def differences(self, target, rivals):
        return self.weight[target].double() - self.weight[rivals].double()


class GGUFHead(DenseHead):
    """Cache the pinned loader's actual dequantized output rows once. No RMSNorm here."""

    def __init__(self, base):
        started = time.monotonic()
        shape = base.store.shapes[base.head]
        if len(shape) != 2 or shape[0] != base.config.vocab_size:
            raise ValueError("Frozen output width does not match declared vocabulary")
        # The pinned qwen35moe loader rejects unknown global tensors, uses an
        # unbiased native F.linear head, and provides both tied/untied head names.
        if "output.bias" in base.store.shapes:
            raise ValueError("This GGUF loader does not implement output.bias")
        weights = torch.empty(tuple(shape), dtype=torch.float32)
        for start in range(0, shape[0], BLOCK):
            end = min(shape[0], start + BLOCK)
            rows = base.store.tensor(base.head, slice(start, end), dtype=torch.float32)
            weights[start:end].copy_(rows)
        super().__init__(weights)
        self.load_seconds = time.monotonic() - started


def readout(scores, y, foil):
    """Rank is one-based. Ties break by ascending token ID, consistent with argmax."""
    ids = torch.arange(scores.numel())
    rank = 1 + int((scores > scores[y]).sum()) + int(((scores == scores[y]) & (ids < y)).sum())
    rivals = scores.clone()
    rivals[y] = -math.inf
    best = int(rivals.argmax())
    return dict(rank=rank, winner=int(scores.argmax()), top_rival=best,
                lead=float(scores[y] - scores[best]),
                foil_margin=None if foil is None else float(scores[y] - scores[foil]))


def pair_geometry(displacement, oracle):
    """Compare movements from the same reset vector in Euclidean head-input coordinates."""
    length = float(displacement.norm())
    reference = float(oracle.norm())
    dot = float(displacement.dot(oracle))
    return dict(norm=length, cosine=None if reference * length == 0 else dot / (reference * length),
                along_oracle=None if reference == 0 else dot / reference,
                norm_ratio=None if reference == 0 else length / reference)


def fit_dual(A, rhs, old):
    """Cyclic dual coordinate ascent for the tightened restricted projection."""
    G = (A @ A.T).numpy()
    diag = np.diag(G)
    alpha = np.zeros(len(rhs), dtype=np.float64)
    alpha[:len(old)] = old
    tightened = rhs + FEASIBILITY_BUFFER
    grad = tightened - np.einsum("ij,j->i", G, alpha)
    for sweep in range(1, MAX_SWEEPS + 1):
        for j, gjj in enumerate(diag):
            if gjj <= 0:
                continue
            step = max(-alpha[j], grad[j] / gjj)
            if step != 0:
                alpha[j] += step
                grad -= step * G[:, j]
        if sweep % 8 == 0:
            grad = tightened - np.einsum("ij,j->i", G, alpha)
            violation = np.where(alpha > 0, np.abs(grad), np.maximum(grad, 0))
            if float(violation.max()) <= 2e-8:
                break
    return torch.from_numpy(alpha), sweep


def certificate(head, y, cuts, alpha, rhs, x):
    """The same alpha represents the primal direction and a feasible original dual."""
    active = alpha > 0
    active_tokens = [j for j, use in zip(cuts, active.tolist(), strict=True) if use]
    weights = alpha[active]
    bounds = rhs[active]
    A = head.differences(y, active_tokens)
    gram = A @ A.T
    norm_sq = float(x.dot(x))
    dual = float(weights.dot(bounds)) - 0.5 * norm_sq
    lower = max(0.0, dual)
    return dict(primal_half_norm_sq=0.5 * norm_sq, dual_half_objective=dual,
                lower_half_norm_sq=lower, gap=0.5 * norm_sq - lower,
                norm=math.sqrt(norm_sq), lower_norm=math.sqrt(2 * lower),
                witness=dict(rivals=active_tokens, alpha=weights.tolist(), rhs=bounds.tolist(),
                             gram=gram.tolist()))


def _batch_vectors(z, n, width):
    t = torch.as_tensor(z).detach().to(dtype=torch.float64, device="cpu")
    if t.shape != (n, width) or not t.isfinite().all():
        raise ValueError("Invalid post-normalization capture")
    return t


@torch.inference_mode()
def qualify_batch(head, reset_z, targets, *, intact_z, packet_z, foils=None, kappa=KAPPA,
                  allow=None, observed_logits=None):
    """Return one JSON-ready diagnostic receipt per case. No checkpoint update or tuning.

    observed_logits is an optional dictionary of actual model-forward full logits keyed
    by 'reset', 'intact', and 'packet'. Every provided tensor must be [cases,vocab].
    allow is a callback returning a bool before full-head scans. A limit yields BLOCKED.
    """
    start = time.monotonic()
    targets = list(map(int, targets))
    n = len(targets)
    vocab, width = head.weight.shape
    foils = [None] * n if foils is None else list(map(int, foils))
    if (not n or len(foils) != n or not math.isfinite(kappa) or kappa <= 0
            or any(not 0 <= y < vocab for y in targets)
            or any(f is not None and (f == y or not 0 <= f < vocab)
                   for y, f in zip(targets, foils, strict=True))):
        raise ValueError("Invalid heads, target/foil IDs or positive margin")
    vectors = {key: _batch_vectors(value, n, width) for key, value in
               (("reset", reset_z), ("intact", intact_z), ("packet", packet_z))}
    z = vectors["reset"]
    reports = [dict(status="BLOCKED", reason="resource_limit", target=y, foil=f, kappa=kappa,
                    native={}, geometry={}, max_capture_logit_error={})
               for y, f in zip(targets, foils, strict=True)]
    scans = 0
    scored_vectors = 0

    def permitted():
        return allow is None or allow()

    def score(batch, dtype):
        nonlocal scans, scored_vectors
        scans += 1
        scored_vectors += len(batch)
        return head.score(batch, dtype)

    def finish():
        shared = dict(full_vocabulary_sweeps=scans, head_vectors=scored_vectors,
                      head_weight_bytes=head.weight.numel() * head.weight.element_size(),
                      head_cache_load_seconds=head.load_seconds,
                      batch_seconds=time.monotonic() - start, batch_cases=n)
        for report in reports:
            report["shared_batch_cost"] = shared
        return reports

    if not permitted():
        return finish()
    full = score(torch.cat(list(vectors.values())), torch.float32).split(n)
    for key, logits in zip(vectors, full, strict=True):
        observed = None
        if observed_logits is not None:
            observed = torch.as_tensor(observed_logits[key]).detach().float().cpu()
            if observed.shape != logits.shape or not observed.isfinite().all():
                raise ValueError("Invalid full native-logit receipt")
        for i, (y, foil) in enumerate(zip(targets, foils, strict=True)):
            reports[i]["native"][key] = readout(logits[i], y, foil)
            if observed is not None:
                error = float((observed[i] - logits[i]).abs().amax())
                reports[i]["max_capture_logit_error"][key] = error
                if error > HEAD_ATOL or int(observed[i].argmax()) != int(logits[i].argmax()):
                    reports[i].update(status="INVALID", reason="native_capture_mismatch")
    if not permitted():
        return finish()
    base = score(z, torch.float64)
    cuts = [[] for _ in range(n)]
    alphas = [torch.empty(0, dtype=torch.float64) for _ in range(n)]
    steps = [0] * n
    x = torch.zeros_like(z)
    live = [i for i in range(n) if reports[i]["status"] != "INVALID"]
    work_scores = base
    for rnd in range(MAX_ROUNDS + 1):
        if not live:
            break
        next_live = []
        for i in live:
            y = targets[i]
            scores = work_scores[i]
            violations = scores - scores[y] + kappa
            violations[y] = -math.inf
            worst = int(violations.argmax())
            worst_violation = float(violations[worst])
            rhs = base[i, cuts[i]] - base[i, y] + kappa
            cert = certificate(head, y, cuts[i], alphas[i], rhs, x[i])
            report = reports[i]
            report.update(certificate=cert, max_violation=worst_violation, worst_rival=worst,
                          oracle_rank_float64=readout(scores, y, foils[i])["rank"],
                          cutting_rounds=rnd, num_cuts=len(cuts[i]), coordinate_sweeps=steps[i])
            report["geometry"] = {key: pair_geometry(vectors[key][i] - z[i], x[i])
                                  for key in ("intact", "packet")}
            gap_tol = GAP_ABS + GAP_REL * max(1.0, cert["primal_half_norm_sq"])
            if worst_violation <= 0 and -1e-9 <= cert["gap"] <= gap_tol:
                report.update(status="CERTIFIED", reason="global_feasibility_and_dual_gap")
                continue
            if rnd == MAX_ROUNDS:
                report.update(reason="round_limit")
                continue
            available = violations.clone()
            available[cuts[i]] = -math.inf
            count = min(CUTS_PER_ROUND, MAX_CUTS - len(cuts[i]), vocab - 1 - len(cuts[i]))
            if count > 0 and float(available.max()) > 0:
                vals, idx = torch.topk(available, count)
                cuts[i].extend(idx[vals > 0].tolist())
            elif worst_violation > 0 and worst not in cuts[i]:
                report.update(reason="cut_limit")
                continue
            if not cuts[i]:
                report.update(reason="no_improving_cut")
                continue
            A = head.differences(y, cuts[i])
            rhs = base[i, cuts[i]] - base[i, y] + kappa
            impossible = (A.abs().amax(dim=1) == 0) & (rhs > 0)
            if impossible.any():
                j = int(impossible.nonzero()[0, 0])
                report.update(status="INFEASIBLE", reason="identical_rows",
                              conflicting_rival=cuts[i][j], contradictory_rhs=float(rhs[j]))
                continue
            before = alphas[i]
            alphas[i], sweeps = fit_dual(A, rhs.numpy(), before.numpy())
            steps[i] += sweeps
            x[i] = A.T @ alphas[i]
            if not x[i].isfinite().all():
                report.update(reason="unstable_restricted_dual")
                continue
            if len(before) == len(alphas[i]) and torch.equal(before, alphas[i]):
                report.update(reason="restricted_dual_stalled")
                continue
            next_live.append(i)
        if not next_live or not permitted():
            break
        # Float64 scans every vocabulary row. No shortlist approximates feasibility.
        work_scores = torch.empty_like(base)
        work_scores[next_live] = score(z[next_live] + x[next_live], torch.float64)
        live = next_live

    verify_ids = [i for i in range(n) if reports[i]["status"] == "CERTIFIED"]
    if verify_ids and permitted():
        native = score(z[verify_ids] + x[verify_ids], torch.float32)
        for j, i in enumerate(verify_ids):
            read = readout(native[j], targets[i], foils[i])
            reports[i]["native"]["oracle"] = read
            if read["rank"] != 1 or read["lead"] < kappa - HEAD_ATOL:
                reports[i].update(status="INVALID", reason="native_oracle_forward_failed")
    else:
        for i in verify_ids:
            reports[i].update(status="BLOCKED", reason="native_validation_budget")
    return finish()
