"""Stage probes that read through the frozen vocabulary head.

The fitted object is one scale per site, estimated on development fit groups only.
Candidate identity enters through frozen head rows, so a held-out word can still be scored.
A failed intact control marks the site UNMEASURABLE. It does not show that the binding is absent.
"""

from __future__ import annotations

import math

import torch

from preregistered import (
    CONTROL_IDENTITY_MIN,
    CONTROL_MARGIN,
    CONTROL_NULL_MAX,
    PROBE_GROUP_MIN,
    PROBE_IDENTITY_MIN,
    PROBE_TEMPLATE_MIN,
    RANDOM_REDRAWS,
    RANDOM_SEED,
)


def alignment(h, u_plus, u_minus):
    """Fixed-head contrast (u_plus - u_minus)·h. No label is used."""
    return float((u_plus - u_minus).double().dot(h.double()))


def fit_scale(margins, targets):
    """Least-squares scale through the origin. targets are +1 or -1."""
    m = torch.tensor(list(margins), dtype=torch.float64)
    y = torch.tensor(list(targets), dtype=torch.float64)
    denom = torch.dot(m, m)
    if float(denom) <= 1e-18 or len(m) == 0:
        return 0.0
    return float(torch.dot(m, y) / denom)


def sign_accuracy(scale, margins, targets):
    if not margins:
        return None
    correct = 0
    for margin, target in zip(margins, targets, strict=True):
        predicted = scale * margin
        if predicted == 0 or target == 0:
            correct += 0.5
        elif (predicted > 0) == (target > 0):
            correct += 1
    return correct / len(margins)


def identity_direction(u_plus, u_minus):
    """A privileged feature that must separate the two head rows when they differ."""
    return (u_plus - u_minus).detach().clone()


def bag_direction(u1, u2):
    return (u1 + u2).detach().clone()


def random_directions(width, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, width, generator=g, dtype=torch.float64)


def leave_one_group_accuracy(rows):
    """rows: list of {group, margin, target}. Fit the scale on the other groups."""
    groups = sorted({r["group"] for r in rows})
    held = []
    scales = []
    for group in groups:
        fit = [r for r in rows if r["group"] != group]
        test = [r for r in rows if r["group"] == group]
        scale = fit_scale([r["margin"] for r in fit], [r["target"] for r in fit])
        scales.append(scale)
        held.extend(
            (scale, r["margin"], r["target"]) for r in test
        )
    if not held:
        return None, None
    correct = sign_accuracy(
        1.0,
        [scale * margin for scale, margin, _ in held],
        [target for _, _, target in held],
    )
    return correct, scales


def fold_accuracy(rows, key):
    """Hold out one value of `key` at a time. The scale is fit on the complement."""
    labels = sorted({r[key] for r in rows})
    judged = []
    for label in labels:
        fit = [r for r in rows if r[key] != label]
        test = [r for r in rows if r[key] == label]
        if not fit or not test:
            continue
        scale = fit_scale([r["margin"] for r in fit], [r["target"] for r in fit])
        judged.extend((scale, r["margin"], r["target"]) for r in test)
    if not judged:
        return None
    return sign_accuracy(
        1.0,
        [scale * margin for scale, margin, _ in judged],
        [target for _, _, target in judged],
    )


def null_accuracies(width, rows, redraws=RANDOM_REDRAWS, seed=RANDOM_SEED):
    """Shuffle labels once per redraw is done by the caller. Here h is replaced."""
    directions = random_directions(width, redraws, seed)
    # The caller passes u_plus - u_minus as `contrast` on each row.
    scores = []
    for draw in directions:
        margins = [float(draw.dot(r["contrast"].double())) for r in rows]
        # A null feature has no fitted scale from real labels. Score the raw sign.
        scores.append(sign_accuracy(1.0, margins, [r["target"] for r in rows]))
    return scores


def judge_site(rows, identity_accuracy, shuffle_accuracy, random_accuracies):
    """Return a status dict. rows are intact-history observations at one site."""
    group_acc, scales = leave_one_group_accuracy(rows)
    template_acc = fold_accuracy(rows, "template")
    identity_holdout = fold_accuracy(rows, "identity")
    random_mean = sum(random_accuracies) / len(random_accuracies) if random_accuracies else None
    apparatus = (
        identity_accuracy is not None
        and identity_accuracy + 1e-12 >= CONTROL_IDENTITY_MIN
        and shuffle_accuracy is not None
        and shuffle_accuracy <= CONTROL_NULL_MAX
        and random_mean is not None
        and random_mean <= CONTROL_NULL_MAX
    )
    if not apparatus:
        status = "INVALID_PROBE"
    elif None in (group_acc, template_acc, identity_holdout, random_mean):
        status = "UNMEASURABLE"
    elif (
        group_acc + 1e-12 >= PROBE_GROUP_MIN
        and template_acc + 1e-12 >= PROBE_TEMPLATE_MIN
        and identity_holdout + 1e-12 >= PROBE_IDENTITY_MIN
        and group_acc >= random_mean + CONTROL_MARGIN
        and all(s > 0 for s in scales)
    ):
        status = "MEASURABLE"
    else:
        status = "UNMEASURABLE"
    return {
        "status": status,
        "group_accuracy": group_acc,
        "template_accuracy": template_acc,
        "identity_holdout": identity_holdout,
        "identity_control": identity_accuracy,
        "shuffle_control": shuffle_accuracy,
        "random_mean": random_mean,
        "scales": scales,
        "information_absent": False,
    }


def finite(value):
    return value is not None and math.isfinite(value)
