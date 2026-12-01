"""Native-head margin, crossed binding interaction, and restoration fraction.

m(h) = (u1 - u2)·h + b1 - b2. With the frozen Qwen head, b is 0.
D uses one fixed value order (v1, v2), the assignment stored by history A.
The mean of the four true-minus-foil margins equals D when each foil is the other value.
"""

from __future__ import annotations


def binary_margin(h, u1, u2, b1=0.0, b2=0.0):
    return (u1 - u2).dot(h) + (b1 - b2)


def logit_gap(logits, i, j):
    return logits[i] - logits[j]


def crossed_d(m_a_q1, m_c_q1, m_a_q2, m_c_q2):
    """Fixed-contrast interaction. Additive bank-only or query-only shifts cancel."""
    return (m_a_q1 - m_c_q1 - m_a_q2 + m_c_q2) / 4.0


def true_foil_mean(m_a_q1, m_c_q1, m_a_q2, m_c_q2):
    """Mean true-minus-foil. C and q2 flip the fixed (v1, v2) contrast."""
    return (m_a_q1 + (-m_c_q1) + (-m_a_q2) + m_c_q2) / 4.0


def restoration(m_patch, m_reset, m_intact, min_denom):
    """R = (m_patch - m_reset) / (m_intact - m_reset).

    Returns None when the intact-versus-reset gap is not positive and large enough.
    None means blocked, not zero. Negative and above-one values are kept.
    """
    denom = m_intact - m_reset
    if denom <= min_denom:
        return None
    return (m_patch - m_reset) / denom


def additive_cancelled(query_shift, bank_shift, base):
    """D is unchanged if every cell gains the same query shift and the same bank shift."""
    a1, c1, a2, c2 = base
    shifted = (
        a1 + query_shift + bank_shift,
        c1 + query_shift + bank_shift,
        a2 + query_shift + bank_shift,
        c2 + query_shift + bank_shift,
    )
    return crossed_d(*base), crossed_d(*shifted)
