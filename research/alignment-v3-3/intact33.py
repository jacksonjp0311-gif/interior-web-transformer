"""Development-only intact controls. Never imported by the deployed reader.

Literal uses exactly the v2.6 reference construction and four emissions.
Canonical renders each observed record with variant-0 query syntax, its
observed value, and a line feed. A fifth emission permits a newline check
after a four-token answer. Full content-prefix eligibility is separate
from both delimiter recovery and unrestricted four-emission exactness.
"""
import hashlib
import math

import paths33
from independent30 import latest, parse_record
from plan30 import cases

NEWLINE = 198


def _plans(book, canonical):
    if book["split"] not in ("train", "dev") or len(book["groups"]) != 12:
        raise ValueError("Intact references are restricted to fit and development data")
    if type(canonical) is not bool:
        raise ValueError("Explicit format required")
    plans = [c for c in cases(book) if c["task"] == "reverse"]
    keys = {(c["group"], c["a"]) for c in plans}
    if (len(plans) != 24 or keys != {(g, a) for g in range(12) for a in (0, 1)}
            or any(len(c["queries"]) != 2 or len(c["history"]) != 3 for c in plans)):
        raise ValueError("Incomplete intact reference grid")
    return plans


def _render(markers, history, query, canonical):
    """No annotations, answer or target length enter this function."""
    if not canonical:
        return sum(history, []) + query
    from interface30 import locate
    from panels26 import record

    def line(ids, is_query):
        loc = locate(ids, markers, is_query)
        if loc is None:
            raise ValueError("Ambiguous marked record")
        k, r, positions = loc
        prefix = record({"markers": markers}, ids[k], ids[r], (), 0)["ids"]
        if is_query:
            return prefix
        return prefix + [ids[i] for i in positions] + [NEWLINE]

    return sum((line(ids, False) for ids in history), []) + line(query, True)


def _flags(out, target):
    n = len(target)
    prefix = out[:n] == target
    newline = out[n] == NEWLINE if n < len(out) else None
    return dict(first_correct=out[0] == target[0], prefix_correct=prefix,
                exact_four=out[:4] == target, eligible=prefix,
                newline_at_length=newline, content_then_newline=prefix and newline is True)


def _format(canonical):
    return "canonical" if canonical else "literal"


def extract(rt, book, tick=None, canonical=False):
    """Return 48 JSON receipts and eligible first-position L40 residuals.

    Both frozen seeds reuse the same references. No evaluation prompt or
    reference is passed through a reset-query scratch cache. H is local to
    alignment analysis and fitting. Only its digest appears in the receipts.
    """
    import torch
    plans = _plans(book, canonical)
    mode = _format(canonical)
    prompts = [_render(book["markers"], [w["ids"] for w in c["history"]],
                       q["ids"], canonical) for c in plans for q in c["queries"]]
    out = [[] for _ in prompts]
    with torch.no_grad():
        # Compute h and its actual native logits together, never rerun the
        # first pass. Release the full sequences before the remaining steps.
        first = torch.stack([f.last.clone() for f in rt.features(prompts)])
        if first.shape[0] != len(prompts) or first.dtype != torch.float32 or not first.isfinite().all():
            raise ArithmeticError("Invalid intact features")
        for p in range(5 if canonical else 4):
            if p == 0:
                logits = rt.head(first)
            else:
                logits = rt.native([q + y for q, y in zip(prompts, out, strict=True)])
            if len(logits) != len(out) or not logits.isfinite().all():
                raise ArithmeticError("Invalid intact native logits")
            winners = logits.argmax(1)
            if p == 0:
                chosen = logits.gather(1, winners[:, None]).flatten()
                competitors = logits.scatter(1, winners[:, None], -torch.inf).amax(1)
                margin = (chosen.double() - competitors.double()).tolist()
            for y, token in zip(out, winners.tolist(), strict=True):
                y.append(token)
            del logits
            if tick:
                tick(f"intact/{book['split']}/{mode}/step-{p+1}")

    # Only now read the task targets. Independent parsing verifies the
    # latest value instead of trusting a positional or cached label.
    rows, H = [], {}
    for c in plans:
        targets = latest(book["markers"], c)
        for j, target in enumerate(targets):
            i = len(rows)
            key = c["group"], c["a"], j
            flags = _flags(out[i], target)
            if flags["eligible"]:
                H[key] = first[i].clone()
            vector = first[i].cpu().numpy().astype("<f4", copy=False)
            rows.append(dict(split=book["split"], format=mode, group=c["group"], a=c["a"], q=j,
                             query=c["queries"][j]["ids"], prompt=prompts[i], target=target,
                             intact=out[i], first_margin=margin[i],
                             h_sha256=hashlib.sha256(vector.tobytes()).hexdigest(), **flags))
    recount(book, rows, canonical)
    return rows, H


def recount(book, rows, canonical=False):
    """Independent prompt reconstruction and content scoring without PyTorch."""
    markers = book["markers"]
    km, rm, vm = markers["fields"][0]

    def expected(rec, query):
        if not canonical:
            return rec["ids"]
        (key, relation), value = parse_record(markers, rec, query)
        prefix = markers["query"][0] + [km, key, rm, relation, vm]
        return prefix if query else prefix + value + [NEWLINE]

    plans = _plans(book, canonical)
    if len(rows) != 48:
        raise ValueError("Wrong reference count")
    i = 0
    for c in plans:
        history = sum((expected(x, False) for x in c["history"]), [])
        for q, target in enumerate(latest(markers, c)):
            r, rec = rows[i], c["queries"][q]
            i += 1
            out = r["intact"]
            if (r["split"] != book["split"] or r["format"] != _format(canonical)
                    or (r["group"], r["a"], r["q"]) != (c["group"], c["a"], q)
                    or r["query"] != rec["ids"] or r["target"] != target
                    or r["prompt"] != history + expected(rec, True)
                    or len(out) != (5 if canonical else 4)
                    or any(type(t) is not int or not 0 <= t < 248320 for t in out)
                    or not math.isfinite(r["first_margin"]) or r["first_margin"] < 0
                    or len(bytes.fromhex(r["h_sha256"])) != 32):
                raise ValueError("Intact receipt or prompt mismatch")
            matches = len(target) <= len(out) and all(out[j] == t for j, t in enumerate(target))
            stop = None if len(target) == len(out) else out[len(target)] == NEWLINE
            if (r["first_correct"] is not (out[0] == target[0])
                    or r["eligible"] is not matches or r["prefix_correct"] is not matches
                    or r["exact_four"] is not (matches and len(target) == 4)
                    or r["newline_at_length"] is not stop
                    or r["content_then_newline"] is not (matches and stop is True)):
                raise ValueError("Invalid intact eligibility or delimiter")
    return dict(n=len(rows), first_correct=sum(r["first_correct"] for r in rows),
                prefix_correct=sum(r["prefix_correct"] for r in rows),
                exact_four=sum(r["exact_four"] for r in rows),
                newline_observed=sum(r["newline_at_length"] is not None for r in rows),
                newline_at_length=sum(r["newline_at_length"] is True for r in rows),
                content_then_newline=sum(r["content_then_newline"] for r in rows),
                eligible=sum(r["eligible"] for r in rows),
                eligible_groups=len({r["group"] for r in rows if r["eligible"]}))
