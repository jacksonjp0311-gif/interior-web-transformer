"""Cache-free deployment and separate, current-chunk-only evaluation instrumentation."""
import json
import time
import torch

import paths24
from geometry24 import row_directions
from memory20 import features, write_features, Features
from qualification21 import FeatureCache


class Stream:
    """Per-stream numeric state only. Geometry is a shared head, with no value history."""
    def __init__(self, runtime, model, geometry=None):
        self.runtime = runtime
        self.model = model
        self.state = model.initial(1)
        self.geometry = geometry if model.arm.startswith("C_") else None
        if self.state.numel()*self.state.element_size() != model.bytes_per_stream:
            raise ValueError("Incorrect carried state size")

    @torch.no_grad()
    def store(self, chunk):
        current = write_features(self.runtime, [chunk])
        if self.model.arm == "A":
            value = current.value
        elif self.model.arm.startswith("B_"):
            value = row_directions(self.runtime, [chunk[-1]])
        else:
            _, value, _ = self.geometry.encode([chunk[-1]])
        self.state = self.model.write(self.state, current.key, value, current.context)

    @torch.no_grad()
    def recall(self, query):
        f = features(self.runtime, [query])
        return self.runtime.head(self.model.query(self.state, f.key, f.context))[0]


class View:
    """An arm receives its own representation and the same frozen context for beta."""
    def __init__(self, parent, family):
        self.parent = parent
        self.family = family
        self.disabled = parent.first.disabled

    def __call__(self, sequences, *, storage=False):
        ids = [tuple(int(i) for i in seq) for seq in sequences]
        common = self.parent.current(ids, storage)
        if not storage or self.family == "A":
            return common
        self.parent.observe(ids)
        values = torch.stack([self.parent.aligned[x][self.family] for x in ids])
        return Features(common.key, values, common.context)


class OfflineCache:
    """Paired evaluation shares expensive frozen features of actually requested chunks.

    This comparison harness is never part of Stream. No candidate list or target
    argument is accepted. Only a STORE event can create an aligned feature.
    """
    def __init__(self, runtime, geometry, split, log):
        self.runtime = runtime
        self.geometry = geometry
        self.split = split
        self.log = log
        self.first = FeatureCache(runtime)
        self.second = FeatureCache(runtime)
        self.aligned = {}
        self.a_diagnostics = {}
        self.views = {name: View(self,name) for name in "ABC"}
        self.batches = 0
        self.store_requests = 0
        self.geometry_seconds = 0.

    def for_arm(self, arm):
        return self.views[arm.split("_")[0]]

    def current(self, ids, storage):
        if storage:
            self.store_requests += len(ids)
        first = self.first(ids, storage=storage)
        second = self.second(ids, storage=storage)
        if any(not torch.equal(getattr(first,k),getattr(second,k)) for k in ("key","value","context")):
            raise ArithmeticError("Frozen current-chunk features differ under identical batch composition")
        self.batches += 1
        return first

    def observe(self, chunks):
        missing = list(dict.fromkeys(chunk for chunk in chunks if chunk not in self.aligned))
        if not missing:
            return
        started = time.monotonic()
        simple, robust, records = self.geometry.encode([seq[-1] for seq in missing])
        self.geometry_seconds += time.monotonic()-started
        for seq, b, c, record in zip(missing, simple, robust, records, strict=True):
            if record["token"] != seq[-1] or seq not in self.first.store_encodings:
                raise ValueError("Geometry was requested outside observed STORE events")
            index = len(self.aligned)
            entry = dict(split=self.split, chunk=seq, index=index, **record)
            self.log.write(json.dumps(entry, separators=(",",":"), allow_nan=False)+"\n")
            self.aligned[seq] = dict(B=b.clone(), C=c.clone(), index=index,
                                     evidence={k:record[k] for k in ("B","C")})
        self.log.flush()

    def resources(self):
        return dict(repeated_feature_checks=self.batches, store_lanes=self.store_requests,
                    unique_query_chunks=len(self.first.encodings), unique_store_chunks=len(self.first.store_encodings),
                    observed_geometry_chunks=len(self.aligned), store_encoding_seconds=self.geometry_seconds)
