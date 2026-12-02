"""Isolated current-chunk Qwen features, differentiable native head and matched controls."""
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import operator
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode


HERE = Path(__file__).resolve().parent
RESET_ATOL = 1e-3


@dataclass
class ChunkFeatures:
    ids: torch.Tensor           # ordinary current token IDs, [T]
    embedding: torch.Tensor     # current input embeddings, [T,H]
    residual: torch.Tensor      # current L40 output, before final normalization, [T,H]
    anchored: torch.Tensor      # lexical anchor plus current first-layer context, [T,H]

    @property
    def last(self):
        return self.residual[-1]


def token_tuple(ids):
    ids = tuple(map(operator.index, ids))
    if not ids or any(i < 0 for i in ids):
        raise ValueError("Expected an unpadded, nonempty chunk of ordinary token IDs")
    return ids


def replay_capacity(state_bytes):
    if operator.index(state_bytes) < 8:
        raise ValueError("The replay ring needs an eight-byte length/cursor header")
    return (state_bytes - 8) // 4


class ResetTrace(TorchFunctionMode):
    """Observe the actual pinned attention, convolution, and fresh delta-state operations."""
    def __init__(self, length):
        self.length = length
        self.convolution = []
        self.attention = []
        self.recurrent = []
        self.frames_valid = True

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kw = kwargs or {}
        value = func(*args, **kw)
        if func is F.conv1d:
            self.frames_valid &= args[0].shape[-1] == self.length
            self.frames_valid &= kw.get("padding", 0) == args[1].shape[-1] - 1
            self.convolution.append(value.detach().clone())
        elif func is F.scaled_dot_product_attention:
            self.frames_valid &= all(t.shape[-2] == self.length for t in args[:3])
            self.frames_valid &= kw.get("is_causal", False)
            self.attention.append(value.detach().clone())
        elif func.__name__ == "new_zeros" and value.ndim == 4:
            self.recurrent.append((list(value.shape), float(value.abs().max())))
        return value


class Runtime:
    """The associative current-chunk path retains no token or activation across calls."""

    @classmethod
    def load(cls, args, deadline=None, max_batch=32):
        legacy = str(HERE.parent / "observability-v1-8")
        if legacy not in sys.path:
            sys.path.insert(0, legacy)
        from campaign import load_runtime
        with torch.inference_mode(False), torch.no_grad():
            base, web = load_runtime(args)
        if len(base.model.layers) != 40:
            raise ValueError("Expected the pinned 40-layer text decoder")
        runtime = cls(base, web, deadline=deadline, max_batch=max_batch)
        from preregistered import ADAPTER_SHA, GGML_SHA, MODEL_SHA256, SOURCE_SHA
        runtime.provenance = dict(model_sha256=MODEL_SHA256, adapter_sha256=ADAPTER_SHA,
                                  library_sha256=GGML_SHA, loader_sha256=dict(SOURCE_SHA))
        return runtime

    def __init__(self, base, web, *, head_weight=None, deadline=None, max_batch=32):
        self.base, self.web = base, web
        self.provenance = {}
        self.deadline, self.max_batch = deadline, operator.index(max_batch)
        if self.max_batch < 1:
            raise ValueError("max_batch must be positive")
        if base.training or any(p.requires_grad for p in base.parameters()):
            raise ValueError("The native checkpoint must be frozen in evaluation mode")
        if web is not None and (web.training or any(p.requires_grad for p in web.parameters())):
            raise ValueError("The historical comparator must be frozen in evaluation mode")
        self.hidden_size = self.width = int(base.config.hidden_size)
        self.vocab_size = int(base.config.vocab_size)
        self.calls = defaultdict(lambda: dict(calls=0, lanes=0, token_positions=0, seconds=0.0))
        self.check_deadline()
        start = time.monotonic()
        with torch.inference_mode(False), torch.no_grad():
            if head_weight is None:
                name = base.head
                if "output.bias" in base.store.shapes:
                    raise ValueError("Unsupported biased GGUF loader")
                self.head_weight = torch.empty((self.vocab_size, self.width), dtype=torch.float32)
                for lo in range(0, self.vocab_size, 4096):
                    hi = min(lo + 4096, self.vocab_size)
                    self.head_weight[lo:hi].copy_(base.store.tensor(name, slice(lo, hi), dtype=torch.float32))
            else:
                self.head_weight = torch.as_tensor(head_weight).detach().clone().float()
        if self.head_weight.shape != (self.vocab_size, self.width):
            raise ValueError("Unexpected native head shape")
        self.head_load_seconds = time.monotonic() - start

    def check_deadline(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise TimeoutError("Registered v2 worker deadline reached")

    @contextmanager
    def _measure(self, path, batch, positions):
        self.check_deadline()
        start = time.monotonic()
        row = self.calls[path]
        row["calls"] += 1
        row["lanes"] += batch
        row["token_positions"] += positions
        try:
            yield
        finally:
            row["seconds"] += time.monotonic() - start

    def resources(self):
        history_bytes = (self.web.initial_packets.numel() * self.web.initial_packets.element_size()
                         if self.web is not None else None)
        return {"paths": {k: dict(v) for k, v in sorted(self.calls.items())}, "provenance":self.provenance,
                "historical_state_bytes":history_bytes,
                "frozen_head_bytes": self.head_weight.numel() * self.head_weight.element_size(),
                "head_cache_load_seconds": self.head_load_seconds, "max_lanes_per_batch": self.max_batch,
                "frozen_parameters_requiring_grad": sum(p.numel() for p in self.base.parameters() if p.requires_grad)}

    def normalized(self, residual):
        eps = self.base.config.eps
        return residual * torch.rsqrt(residual.square().mean(-1, keepdim=True) + eps) * self.base.output_norm

    def head(self, residual):
        """Autograd reaches the actual pre-norm injection. U and RMS multiplier are frozen."""
        if residual.shape[-1] != self.width or residual.dtype != self.head_weight.dtype:
            raise ValueError("Expected final residual in frozen CPU float32 coordinates")
        n = residual.numel() // self.width
        with self._measure("native_head", n, n):
            return F.linear(self.normalized(residual), self.head_weight)

    def _batches(self, chunks, position_budget=None):
        buckets = defaultdict(list)
        for index, row in enumerate(chunks):
            ids = token_tuple(row)
            if len(ids) > self.base.config.max_position_embeddings or max(ids) >= self.vocab_size:
                raise ValueError("Chunk exceeds model context or vocabulary")
            buckets[len(ids)].append((index, ids))
        for length, group in buckets.items():
            size = min(self.max_batch, max(1, position_budget // length)) if position_budget else self.max_batch
            for start in range(0, len(group), size):
                positions, ids = zip(*group[start:start+size])
                yield list(positions), torch.tensor(ids, dtype=torch.long)

    def _encode(self, ids, path, *, keep_anchor=False, first_only=False):
        """Exact pinned decoder arithmetic through L40. No cached positions, KV or recurrence."""
        with self._measure(path, ids.shape[0], ids.numel()), torch.no_grad():
            embeddings = self.base.embed(ids)
            hidden = embeddings
            pos = torch.arange(ids.size(1), device=hidden.device)
            phase = torch.outer(pos.to(self.base.inv_freq.dtype), self.base.inv_freq)[:, None, :]
            angles = phase.cos(), phase.sin()
            anchored = None
            for i, layer in enumerate(self.base.model.layers):
                hidden = layer(hidden, angles)
                if i == 0 and keep_anchor:
                    # Every operation except the first frozen layer itself is per-token.
                    lexical_rms = embeddings.square().mean(-1, keepdim=True).sqrt()
                    contextual_rms = hidden.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-8)
                    anchored = embeddings + 0.125 * (lexical_rms / contextual_rms) * hidden
                if first_only:
                    break
            return embeddings, hidden, anchored

    def lexical(self, chunks):
        """Two lexical anchors contextualized by one actual causal layer on this chunk."""
        chunks = list(chunks)
        output = [None] * len(chunks)
        with torch.inference_mode(False), torch.no_grad():
            for places, ids in self._batches(chunks):
                if ids.shape[1] < 2:
                    raise ValueError("A STORE needs its fixed prefix and identifier")
                _, _, rows = self._encode(ids, "current_store_first_block", keep_anchor=True, first_only=True)
                for lane, index in enumerate(places):
                    output[index] = (rows[lane, 1].clone(), rows[lane, -1].clone())
        return output

    def features(self, chunks):
        chunks = list(chunks)
        output = [None] * len(chunks)
        # Ordinary tensors can be saved for the trainable read/write backward.
        with torch.inference_mode(False), torch.no_grad():
            for places, ids in self._batches(chunks):
                emb, h, anchored = self._encode(ids, "current_chunk_features", keep_anchor=True)
                for i, index in enumerate(places):
                    output[index] = ChunkFeatures(ids[i].clone(), emb[i].clone(), h[i].clone(), anchored[i].clone())
        return output

    @torch.no_grad()
    def native(self, chunks):
        """Exact native head after independently encoding each chunk as ordinary history."""
        chunks = list(chunks)
        result = torch.empty((len(chunks), self.vocab_size), dtype=torch.float32)
        for places, ids in self._batches(chunks):
            _, hidden, _ = self._encode(ids, "native_context")
            result[places] = self.head(hidden[:, -1])
        return result

    @torch.no_grad()
    def reset_check(self, history_a, history_b, query, atol=RESET_ATOL):
        """Compare a fresh pinned base.forward reference with disabled-memory queries."""
        a, b, q = map(token_tuple, (history_a, history_b, query))
        if len({a, b, q}) != 3:
            raise ValueError("Reset probe needs two distinct histories and a separate query")
        ids = torch.tensor([q], dtype=torch.long)
        reference = ResetTrace(len(q))
        with self._measure("reset_reference_native_full", 1, len(q)), reference:
            raw = self.base(input_ids=ids, use_cache=False).logits[:, -1].clone()
        traces = []
        for prior in (a, b):
            self.native([prior])
            tr = ResetTrace(len(q))
            with tr:
                _, hidden, _ = self._encode(ids, "reset_disabled_query")
                logits = self.head(hidden[:, -1])
            traces.append((tr, logits))
        delta = sum(int(layer.is_delta) for layer in self.base.model.layers)
        attn = len(self.base.model.layers) - delta
        if delta < 1 or attn < 1:
            raise ValueError("This reset fixture must exercise both DeltaNet and ordinary attention")
        def structure(t):
            return (bool(t.frames_valid) and len(t.convolution) == len(t.recurrent) == delta
                    and len(t.attention) == attn and all(v == 0 for _, v in t.recurrent))
        valid = structure(reference)
        rows = []
        for tr, logits in traces:
            item = {"trace_valid": structure(tr) and tr.recurrent == reference.recurrent,
                    "max_logit_error": float((raw - logits).abs().max()),
                    "same_unrestricted_winner": int(raw.argmax()) == int(logits.argmax())}
            for kind in ("attention", "convolution"):
                first, second = getattr(reference, kind), getattr(tr, kind)
                item[kind + "_max_error"] = (
                    max(float((x - y).abs().max()) for x, y in zip(first, second, strict=True))
                    if len(first) == len(second) and first else None)
            valid &= (item["trace_valid"] and item["same_unrestricted_winner"] and
                      all(item[k] is not None and item[k] <= atol for k in
                          ("max_logit_error", "attention_max_error", "convolution_max_error")))
            rows.append(item)
        between = float((traces[0][1] - traces[1][1]).abs().max())
        return {"status":"PASS" if valid and between <= atol else "FAIL",
                "tolerance":atol, "attention_layers":attn, "delta_and_convolution_layers":delta,
                "full_vocabulary_size":self.vocab_size,"reference_frames_valid":structure(reference),
                "between_histories_max_logit_difference":between,"history_comparisons":rows,
                "reference_winner":int(raw.argmax()), "query_positions":len(q),
                "history_positions":[len(a), len(b)]}

    def _old_call(self, ids, banks, operation):
        if self.web is None:
            raise ValueError("Frozen historical adapter is required")
        old, metrics = self.web.packet_state, self.web.last_metrics
        # All splices still receive the full current token chunk. The LM head
        # acts independently per token, so it may score just the last position.
        last_layer = self.base.model.layers[-1]
        with self._measure(operation, ids.size(0), ids.numel()), torch.no_grad():
            hook = last_layer.register_forward_hook(lambda mod, args, output: output[:, -1:])
            try:
                self.web.packet_state = banks
                logits = self.web(ids)[:, -1].detach().clone()
                updated = self.web.packet_state.detach().clone()
            finally:
                hook.remove()
                self.web.packet_state, self.web.last_metrics = old, metrics
        return logits, updated

    def _old_write(self, histories):
        prior = [None] * len(histories)
        for t in range(max(map(len, histories), default=0)):
            use = [i for i, h in enumerate(histories) if t < len(h)]
            for indices, ids in self._batches([histories[i][t] for i in use], position_budget=128):
                original = [use[i] for i in indices]
                banks = None if t == 0 else torch.stack([prior[i] for i in original])
                _, committed = self._old_call(ids, banks, "historical_store")
                for i, idx in enumerate(original):
                    prior[idx] = committed[i].clone()
        return [p if p is not None else self.web.initial_packets.detach() for p in prior]

    @torch.no_grad()
    def historical(self, histories, donor_histories, queries):
        """Real historical model forwards for a recipient, reciprocal donor and literal zero."""
        histories, donor_histories, queries = list(histories), list(donor_histories), list(queries)
        n = len(queries)
        if not n or n != len(histories) or n != len(donor_histories):
            raise ValueError("Expect one correct history, donor and query per historical lane")
        paths = [tuple(token_tuple(c) for c in h) for h in [*histories, *donor_histories]]
        # Identical donor streams share an exact write. Each bank gets a real query.
        unique = list(dict.fromkeys(paths))
        banks = dict(zip(unique, self._old_write(unique), strict=True))
        zero = torch.zeros_like(self.web.initial_packets)
        packed = [*[banks[p] for p in paths], *[zero] * n]
        scores = torch.empty(3*n, self.vocab_size, dtype=torch.float32)
        for indices, ids in self._batches(queries * 3, position_budget=128):
            scores[indices], _ = self._old_call(ids, torch.stack([packed[i] for i in indices]),
                                                "historical_query")
        return dict(zip(("correct", "swapped", "zero"), scores.split(n), strict=True))

    @torch.no_grad()
    def history_controls(self, histories, queries, state_bytes):
        """Untouched intact-history vs last-token ring with exactly the nominal byte capacity."""
        histories, queries = list(histories), list(queries)
        if len(histories) != len(queries):
            raise ValueError("History controls require one query per history")
        capacity = replay_capacity(state_bytes)
        intact, replay = [], []
        for history, query in zip(histories, queries, strict=True):
            h = tuple(t for chunk in history for t in token_tuple(chunk))
            q = token_tuple(query)
            intact.append(h + q)
            replay.append((h[-capacity:] if capacity else ()) + q)
        # When both baselines use exactly the same token sequence, one
        # deterministic native calculation is sufficient for the two scores.
        keys = list(dict.fromkeys([*intact, *replay]))
        book = dict(zip(keys, self.native(keys), strict=True))
        if not queries:
            empty = torch.empty(0, self.vocab_size)
            return {"intact":empty,"replay":empty.clone()}
        return {"intact":torch.stack([book[k] for k in intact]),
                "replay":torch.stack([book[k] for k in replay])}
