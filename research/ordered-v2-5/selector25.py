"""A learned local role tagger for delimited synthetic records.

Only the training side consumes annotations. A deployed Selector has a global
projection, four output columns and no vocabulary table or per-stream state.
"""
from collections import Counter
from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F


VERSION = "iwt-selector-v2.5"
FEATURES = 256
RIDGE = 0.015
THRESHOLD = 0.55
NONE, KEY, RELATION, VALUE, BOUNDARY = range(5)
TAGS = ("other", "key", "relation", "value", "boundary")


def _projection(width, seed):
    # Signed, randomly permuted folding has exactly one nonzero per input row.
    random = torch.Generator().manual_seed(251000 + seed)
    order = torch.randperm(width, generator=random)
    sign = (2 * torch.randint(2, (width,), generator=random) - 1).float()
    return order, sign


def _frozen(rt, ids):
    x = rt.base.embed(torch.tensor([ids], dtype=torch.long))[0].detach().float()
    if x.ndim != 2 or len(x) != len(ids) or not torch.isfinite(x).all():
        raise ValueError("Invalid current-token features")
    return x


def _fold(x, order, sign):
    raw = x.index_select(-1, order) * sign
    padded = F.pad(raw, (0, (-len(sign)) % FEATURES))
    return F.normalize(padded.view(len(x), -1, FEATURES).sum(1), dim=1)


def _context(x):
    # The two directions have different weights. No absolute index enters a score.
    context = x.clone()
    context[1:] += 0.05 * x[:-1]
    context[:-1] += 0.10 * x[1:]
    return F.normalize(context, dim=1)


def _labels(scores):
    best, index = scores.max(1)
    return torch.where(best > THRESHOLD, index + 1, 0).tolist()


def _parse(labels, query):
    if any(labels.count(role) != 1 for role in (KEY, RELATION, VALUE)):
        return None
    key, relation = labels.index(KEY) + 1, labels.index(RELATION) + 1
    start = labels.index(VALUE) + 1
    if max(key, relation) >= len(labels) or labels[key] or labels[relation]:
        return None
    if query:
        return (key, relation, ()) if start == len(labels) else None
    stop = next((i for i in range(start, len(labels)) if labels[i]), len(labels))
    if not 1 <= stop - start <= 4:
        return None
    return key, relation, tuple(range(start, stop))


class Selector:
    def __init__(self, seed, order, sign, weight):
        self.seed = seed
        self.order = order
        self.sign = sign
        self.weight = weight

    @property
    def shared_bytes(self):
        return sum(t.numel() * t.element_size() for t in (self.order, self.sign, self.weight))

    @torch.no_grad()
    def select(self, rt, ids, query):
        """Parse only this complete current chunk, before token generation."""
        if not ids:
            return None
        features = _fold(_frozen(rt, ids), self.order, self.sign)
        return _parse(_labels(_context(features) @ self.weight), query)

    def save(self, path):
        with Path(path).open("xb") as out:
            torch.save(dict(version=VERSION, seed=self.seed, order=self.order,
                            sign=self.sign, weight=self.weight), out)


def load(path):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if obj["version"] != VERSION or obj["seed"] not in (201, 202):
        raise ValueError("Wrong selector revision or seed")
    order, sign, weight = (obj[k] for k in ("order", "sign", "weight"))
    if (order.ndim != 1 or not order.numel() or order.dtype != torch.int64
            or sign.shape != order.shape or sign.dtype != torch.float32
            or weight.shape != (FEATURES, 4) or weight.dtype != torch.float32
            or not torch.isfinite(weight).all()
            or not torch.equal(order.sort().values, torch.arange(len(order)))
            or not sign.abs().eq(1).all()):
        raise ValueError("Invalid selector parameters")
    return Selector(obj["seed"], order, sign, weight.detach())


def _records(book):
    for g in book["groups"]:
        for var in g["variants"]:
            for a in ("0", "1"):
                for r in var["facts"][a]:
                    yield r, False
            for r in var["questions"]:
                yield r, True
        yield g["absent"], True
    for r in book["competitors"]:
        yield r, False


def _annotations(r, query):
    # Supervise field introducers from annotated roles. The recurring nonfinal
    # value suffix supplies the boundary class. Queries end at an answer prompt.
    k, rel, values = r["key"], r["relation"], r["value"]
    n = len(r["ids"])
    if (not (0 < k < n and 0 < rel < n and k != rel)
            or bool(values) == query or len(values) > 4):
        raise ValueError("Invalid training roles")
    if values and (list(values) != list(range(values[0], values[-1]+1))
                   or values[0] < 1 or values[-1] >= n):
        raise ValueError("Invalid training span")
    out = [(k-1, KEY), (rel-1, RELATION), (n-1 if query else values[0]-1, VALUE)]
    if values and values[-1] + 1 < n:
        out.append((values[-1]+1, BOUNDARY))
    return out


@torch.no_grad()
def fit(rt, book, seed):
    """One supervised, class-balanced normal solve. Never called on eval books."""
    if book.get("split") != "train" or seed not in (201, 202):
        raise ValueError("Only train and registered seeds are allowed")
    records = list(_records(book))
    positive = {}
    for r, query in records:
        for i, cls in _annotations(r, query):
            word = r["ids"][i]
            if positive.setdefault(word, cls) != cls:
                raise ValueError("Conflicting field cues in training examples")
    # Local, fit-only map prevents assigning contradictory negatives to an
    # optional cue which can occur both before and after a value. It is not saved.
    chunks = [r["ids"] for r, _ in records] + [p["ids"][:-1] for p in book["language"]]
    vocab = sorted({token for chunk in chunks for token in chunk})
    base = _frozen(rt, vocab)
    width = base.shape[1]
    order, sign = _projection(width, seed)
    folded = _fold(base, order, sign)
    lookup = {token: i for i, token in enumerate(vocab)}
    x = torch.cat([_context(folded[[lookup[t] for t in ids]]) for ids in chunks])
    # Ordinary prompts contribute negatives, excluding any token also used as
    # a positive structural cue in the synthetic training records.
    y = torch.tensor([positive.get(t, NONE) if i < len(records) or t not in positive else -1
                      for i, ids in enumerate(chunks) for t in ids])
    keep = y >= 0
    counts = torch.bincount(y[keep], minlength=5)
    if min(counts) < 1:
        raise ValueError("Training set missing a tag class")
    design = x[keep].double()
    targets = F.one_hot(y[keep], 5)[:, 1:].double()
    weighted = design.T / counts[y[keep]].double()
    gram = weighted @ design + RIDGE * torch.eye(FEATURES, dtype=torch.float64)
    coef = torch.linalg.solve(gram, weighted @ targets).float()
    if not torch.isfinite(coef).all():
        raise ArithmeticError("Nonfinite selector coefficients")
    model = Selector(seed, order, sign, coef)
    pred = _labels(x @ coef)
    correct = Counter(truth for score, truth in zip(pred, y.tolist(), strict=True) if score == truth)
    exact = Counter()
    offset = 0
    for i, ids in enumerate(chunks):
        tags = pred[offset:offset+len(ids)]
        offset += len(ids)
        if i >= len(records):
            exact["language"] += int(_parse(tags, True) is None)
        else:
            r, query = records[i]
            truth = (r["key"], r["relation"], tuple(r["value"]))
            exact["query" if query else "store"] += int(_parse(tags, query) == truth)
    queries = sum(query for _, query in records)
    receipt = dict(version=VERSION, seed=seed, source_split=book["split"], train_groups=len(book["groups"]),
                   store_records=len(records)-queries, query_records=queries, language_records=len(book["language"]),
                   samples_by_class=dict(zip(TAGS, counts.tolist(), strict=True)), features=FEATURES,
                   width=width, trainable_scalars=coef.numel(), shared_bytes=model.shared_bytes,
                   state_bytes=0, ridge=RIDGE, threshold=THRESHOLD,
                   per_class_correct={name:correct[i] for i,name in enumerate(TAGS)},
                   train_store_exact=exact["store"], train_query_exact=exact["query"],
                   train_language_rejected=exact["language"],
                   coefficients_sha256=sha256(coef.numpy().tobytes()).hexdigest())
    return model, receipt
