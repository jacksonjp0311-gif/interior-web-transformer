"""Turn one native logit row into a replayable prediction. No checkpoint is loaded."""

from __future__ import annotations

import torch

from margin import restoration


def score_logits(logits, true_id, foil_id, candidates):
    row = logits.detach().float().reshape(-1)
    true_id = int(true_id)
    foil_id = int(foil_id)
    cand = [int(c) for c in candidates]
    winner = int(row.argmax())
    restricted = cand[int(row[cand].argmax())]
    return {
        "winner": winner,
        "restricted_winner": restricted,
        "unrestricted_hit": winner == true_id,
        "restricted_hit": restricted == true_id,
        "true_id": true_id,
        "foil_id": foil_id,
        "true_logit": float(row[true_id]),
        "foil_logit": float(row[foil_id]),
        "margin": float(row[true_id] - row[foil_id]),
        "logsumexp": float(torch.logsumexp(row, dim=0)),
        "candidate_logits": {str(c): float(row[c]) for c in cand},
    }


def nll(logits, target):
    row = logits.detach().float().reshape(-1)
    return float(torch.logsumexp(row, dim=0) - row[int(target)])


def build_record(
    m_patch,
    m_reset,
    m_intact,
    patch_winner,
    donor_winner,
    random_margin,
    random_winner,
    same_winner,
    reset_winner,
    zero_winner,
    wrong_winner,
    true_id,
    aligned,
    min_denom,
    same_logits_changed=False,
):
    """One context group at one site. A blocked denominator is not stored as R = 0."""
    restored = restoration(m_patch, m_reset, m_intact, min_denom)
    random_r = None if restored is None else restoration(random_margin, m_reset, m_intact, min_denom)
    return {
        "aligned": bool(aligned),
        "denom_ok": restored is not None,
        "R": restored,
        "donor_match": int(patch_winner) == int(donor_winner),
        "random_R": random_r,
        "random_donor_match": int(random_winner) == int(donor_winner),
        "same_history_changed": bool(same_logits_changed) or int(same_winner) != int(reset_winner),
        "zero_donor_match": int(zero_winner) == int(true_id),
        "wrong_history_true_match": int(wrong_winner) == int(true_id),
    }
