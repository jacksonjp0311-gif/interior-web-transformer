"""Token sequences for one context group. No model and no labels enter the forward."""

from __future__ import annotations


def _cat(parts):
    out = []
    for part in parts:
        out.extend(part)
    return out


def intact_single(ctx, donor=False):
    tag = "single_donor" if donor else "single"
    return _cat([ctx["form"][tag]["histories"][0], ctx["queries"][0]])


def matched_reset(ctx):
    return _cat([ctx["position_prefix"], ctx["queries"][0]])


def genuine_reset(ctx):
    return list(ctx["queries"][0])


def queried_answer(ctx, form, query_index):
    """The answers array follows statement order. The query index identifies the person."""
    history = ctx["form"][form]
    return history["answers"][history["key_order"].index(query_index)]


def crossed(ctx, form, query_index):
    return _cat([*ctx["form"][form]["histories"], ctx["queries"][query_index]])


def answer_index(ids):
    if not ids:
        raise ValueError("Empty sequence")
    return len(ids) - 1


def value_index(ctx, tag="single"):
    return ctx["form"][tag]["value_positions"][0]


def key_index(ctx, ids, key_slot=0):
    """Absolute index of the key inside the trailing query, not the earlier statement."""
    key = ctx["key_ids"][key_slot]
    query = ctx["queries"][key_slot]
    start = len(ids) - len(query)
    if ids[start:] != list(query):
        raise ValueError("Sequence does not end in the registered query")
    relative = list(query).index(key)
    return start + relative


def history_positions(ctx, ids, tag="single", statement=0, key_slot=0):
    """Absolute indexes for the answer, the historical value, the historical key, and the query key."""
    histories = ctx["form"][tag]["histories"]
    hist = histories[statement]
    base = sum(len(piece) for piece in histories[:statement])
    key = ctx["key_ids"][key_slot]
    return {
        "answer": answer_index(ids),
        "value": base + ctx["form"][tag]["value_positions"][statement],
        "history_key": base + list(hist).index(key),
        "query_key": key_index(ctx, ids, key_slot),
    }
