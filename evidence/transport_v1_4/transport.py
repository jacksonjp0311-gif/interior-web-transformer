"""Rank-four fixed-query directional transport of the frozen normalized Qwen residual.

Everything measured here uses a single query token and a supplied incoming bank.
No parameter is updated. See LENS.md for the estimator and reference comparison.
"""
import hashlib

import torch
from torch.nn import functional as F


SITES = (1, 3, 5)
RANK = 4
STEP = 0.01
QUERY = 100
WIDTH = 32


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(x):
    return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def normalized(base, hidden):
    """Exactly the local decoder's final RMSNorm, including its learned GGUF scale."""
    return hidden * torch.rsqrt(hidden.square().mean(-1, keepdim=True) + base.config.eps) * base.output_norm


@torch.inference_mode()
def capture(web, banks, interventions=None):
    """Read genuine post-splice tensors and optionally add lane-specific deltas.

    The splice already computed its outgoing bank when the hook runs. The delta
    changes only its residual output. Subsequent layers/splices execute normally.
    """
    interventions = {} if interventions is None else interventions
    require(set(interventions) <= set(SITES), "Unexpected intervention site")
    require(banks.ndim == 3 and len(banks) > 0, "Incoming bank shape")
    post, injection, tail, handles = {}, {}, {}, []
    saved_state = web.packet_state
    saved_metrics = getattr(web, "last_metrics", None)

    def read_injection(site):
        def hook(_, inputs, out):
            require(site not in injection and out.shape[1] == 1, "Repeated or multi-position read")
            injection[site] = out[:, 0].detach().clone()
        return hook

    def read_splice(site):
        def hook(_, inputs, out):
            hidden, updated, attention = out
            require(site not in post and hidden.shape[1] == 1, "Repeated or multi-position splice")
            require(torch.equal(hidden[:, 0], inputs[0][:, 0] + injection[site].to(hidden.dtype)),
                    "Captured read output differs from actual residual addition")
            if site in interventions:
                delta = interventions[site]
                require(delta.shape == hidden[:, 0].shape, "Residual perturbation shape")
                hidden = hidden + delta[:, None, :].to(hidden)
            post[site] = hidden[:, 0].detach().clone()
            return hidden, updated, attention
        return hook

    def read_final(_, inputs, out):
        hidden = out[0] if isinstance(out, tuple) else out
        require(not tail and hidden.shape[1] == 1, "Repeated or multi-position final residual")
        tail["z"] = normalized(web.base, hidden[:, 0]).detach().clone()

    try:
        for site in SITES:
            splice = web.splices[site - 1]
            handles.append(splice.read["output"].register_forward_hook(read_injection(site)))
            handles.append(splice.register_forward_hook(read_splice(site)))
        handles.append(web.base.model.layers[-1].register_forward_hook(read_final))
        web.packet_state = banks
        logits = web(torch.full((len(banks), 1), QUERY, device=banks.device, dtype=torch.long))[:, 0]
        require(set(post) == set(injection) == set(SITES) and "z" in tail and torch.isfinite(logits).all(),
                "Incomplete or nonfinite query capture")
        return dict(post=post, injection=injection, z=tail["z"], logits=logits)
    finally:
        for handle in handles:
            handle.remove()
        web.packet_state = saved_state
        if saved_metrics is not None:
            web.last_metrics = saved_metrics


def basis(reference_delta):
    """Uncentered top right singular vectors of bank-induced calibration deltas."""
    x = reference_delta.double()
    _, singular, vt = torch.linalg.svd(x, full_matrices=False)
    require(len(singular) >= RANK and singular[RANK-1] > torch.finfo(x.dtype).eps * max(x.shape) * singular[0],
            "Insufficient calibration perturbation rank")
    q = vt[:RANK].clone()
    pivot = q.abs().argmax(1)
    q *= q[torch.arange(RANK), pivot].sign()[:, None]
    energy = singular.square()
    return q, (energy[:RANK].sum()/energy.sum()).item(), singular[:RANK].tolist()


def one_site_batch(site_labels, vectors):
    """Give each lane one intervention, leaving its other named sites unperturbed."""
    return {site: torch.where((site_labels == site)[:, None], vectors, 0.) for site in SITES}


@torch.inference_mode()
def fit(web, zero_capture, refs_by_site, center_banks, center_posts):
    """Average two central directional secants per basis axis, independently per replica."""
    require(len(center_banks) == 2 and len(zero_capture["z"]) == 1, "Fit requires two centers and one zero")
    sites, bank_ids, directions = [], [], []
    factors, receipts = {}, []
    steps = {}
    for site in SITES:
        x = refs_by_site[site].double() - zero_capture["post"][site].double()
        require(len(x) == 128, "Exactly two prototype contexts across both domains required")
        q, energy, singular = basis(x)
        eps = STEP * center_posts[site].double().norm(dim=1).clamp_min(1.)
        require(eps.shape == (2,), "Finite difference center count")
        steps[site] = eps
        # Within each site: center 0 then 1; within center: (+u0,-u0,+u1,-u1,...).
        for center in range(2):
            signed = torch.stack((q, -q), dim=1).reshape(2*RANK, -1) * eps[center]
            directions.append(signed)
            bank_ids.extend([center] * (2*RANK))
            sites.extend([site] * (2*RANK))
        factors[site] = q
        receipts.append(dict(site=site, rank=RANK, reference_rows=len(x), center_count=2,
                             epsilons=eps.tolist(), singular_values=singular,
                             captured_reference_energy=energy, q_sha256=digest(q),
                             q_dtype="float64", t_dtype="float64"))
    labels = torch.tensor(sites)
    delta = torch.cat(directions)
    counter = capture(web, center_banks[bank_ids], one_site_batch(labels, delta))["z"].double()
    models = {}
    for record in receipts:
        site = record["site"]
        endpoints = counter[labels == site].reshape(2, RANK, 2, -1)
        columns = (endpoints[:, :, 0] - endpoints[:, :, 1]) / (2 * steps[site][:, None, None])
        t = columns.mean(0).contiguous()
        require(torch.isfinite(t).all(), "Nonfinite directional finite difference")
        record.update(t_sha256=digest(t), center_t_sha256=digest(columns), t_frobenius_norm=t.norm().item(),
                      q_shape=list(factors[site].shape), t_shape=list(t.shape))
        models[site] = factors[site], t
    return models, receipts


def mapped_delta(model, source_delta):
    q, t = model
    return (source_delta.double() @ q.T) @ t


def candidates_from(scores, starts):
    ids = starts[:, None] + torch.arange(WIDTH, device=starts.device)
    return scores.gather(1, ids)


def native_scores(logits, starts):
    values = logits.expand(len(starts), -1) if len(logits) == 1 else logits
    require(len(values) == len(starts), "Native score row count")
    return dict(restricted_logits=candidates_from(values, starts), full_winner=values.argmax(1))


def head_scan(base, states, starts):
    """Apply the checkpoint's true vocabulary matrix to all requested lens states.

    Read each GGUF head shard once. Keep all 32 candidate scores and the global
    argmax without storing an [all lens lanes, vocabulary] matrix. Earliest ID
    wins exact ties, including ties between shards.
    """
    n = len(starts)
    require(n and len(states) == n and starts.min() >= 0 and starts.max()+WIDTH <= base.config.vocab_size,
            "Invalid query candidate alphabet")
    ids = starts[:, None] + torch.arange(WIDTH)
    restricted = torch.empty((n, WIDTH), dtype=states.dtype)
    best = torch.full((n,), -torch.inf, dtype=states.dtype)
    winners = torch.zeros(n, dtype=torch.long)
    for first in range(0, base.config.vocab_size, 4096):
        stop = min(first + 4096, base.config.vocab_size)
        weight = base.store.tensor(base.head, slice(first, stop), device=states.device, dtype=states.dtype)
        scores = F.linear(states, weight)
        vals, token = scores.max(1)
        improve = vals > best
        winners = torch.where(improve, first + token, winners)
        best = torch.maximum(best, vals)
        row, col = torch.where((ids >= first) & (ids < stop))
        restricted[row, col] = scores[row, ids[row, col] - first]
    require(torch.isfinite(best).all() and torch.isfinite(restricted).all(), "Nonfinite lens output")
    return dict(restricted_logits=restricted, full_winner=winners)


def candidate_delta(base, delta_z, starts):
    """Direct W_U J delta_h on 32 candidate rows, avoiding subtraction of base logits."""
    result = torch.empty((len(starts), WIDTH), dtype=torch.float64)
    for start in starts.unique().tolist():
        rows = starts == start
        weight = base.store.tensor(base.head, slice(start, start + WIDTH)).double()
        result[rows] = delta_z[rows] @ weight.T
    return result


def _contrasts(web, banks, own_capture, zero_capture, models, starts):
    n = len(banks)
    require(n == len(starts) == len(own_capture["z"]) and len(zero_capture["z"]) == 1,
            "Paired query batch shape")
    changes = {s: own_capture["post"][s] - zero_capture["post"][s] for s in SITES}
    predictions = {s: mapped_delta(models[s], changes[s]) for s in SITES}
    # A final unperturbed lane in the same packed forward supplies the matched
    # control for the one-site clamp, minimizing batch-kernel subtraction error.
    site_labels = torch.tensor([s for s in SITES for _ in range(n)] + [0])
    packed = torch.cat([changes[s] for s in SITES] + [torch.zeros_like(changes[SITES[0]][:1])])
    controls = banks.new_zeros((1, *banks.shape[1:])).expand(len(packed), -1, -1)
    clamped = capture(web, controls, one_site_batch(site_labels, packed))["logits"]
    natural_zero = candidates_from(zero_capture["logits"].expand(n, -1), starts).double()
    packed_zero = candidates_from(clamped[-1:].expand(n, -1), starts).double()
    natural = candidates_from(own_capture["logits"], starts).double() - natural_zero
    rows = {}
    for j, site in enumerate(SITES):
        actual = candidates_from(clamped[j*n:(j+1)*n], starts).double() - packed_zero
        rows[site] = dict(clamp_delta=actual, pred_delta=candidate_delta(web.base, predictions[site], starts),
                          natural_delta=natural)
    return rows, predictions


@torch.inference_mode()
def validation(web, banks, own_capture, zero_capture, models, starts):
    """Calibration-only holdout check on the three sites without any refitting."""
    records, _ = _contrasts(web, banks, own_capture, zero_capture, models, torch.as_tensor(starts))
    return records


@torch.inference_mode()
def evaluate(web, banks, own_capture, zero_capture, models, starts):
    starts = torch.as_tensor(starts, dtype=torch.long)
    records, predictions = _contrasts(web, banks, own_capture, zero_capture, models, starts)
    n = len(starts)
    zero_native = native_scores(zero_capture["logits"], starts)
    states, order = [], []
    for site in SITES:
        states.extend([normalized(web.base, own_capture["post"][site]),
                       normalized(web.base, zero_capture["post"][site]).expand(n, -1),
                       (zero_capture["z"].double() + predictions[site]).float()])
        order.extend([(site, "ordinary"), (site, "ordinary_zero"), (site, "jacobian")])
        records[site]["jacobian_zero"] = zero_native
    packed = head_scan(web.base, torch.cat(states), starts.repeat(len(states)))
    for j, (site, name) in enumerate(order):
        records[site][name] = {k: value[j*n:(j+1)*n] for k, value in packed.items()}
    return dict(sites=records, native=native_scores(own_capture["logits"], starts), native_zero=zero_native)
