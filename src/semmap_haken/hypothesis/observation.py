"""Fixed observation opportunities, independent of held-out relation labels.

No dense N x N matrix. Supports word positions in a document and document
co-presence of concepts across a corpus.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class ObservationSupport:
    eligible: tuple[bool, ...]
    positions: tuple[int, ...] | None = None
    max_distance: int | None = None
    document_masks: tuple[int, ...] | None = None
    allow_self: bool = True
    simple_edges: bool = False

    def __post_init__(self):
        n = len(self.eligible)
        if self.positions is not None and len(self.positions) != n:
            raise ValueError("Position support length mismatch")
        if self.max_distance is not None and (
            self.positions is None or self.max_distance < 0
        ):
            raise ValueError("Distance support requires positions and nonnegative radius")
        if self.document_masks is not None and (
            len(self.document_masks) != n or any(m < 0 for m in self.document_masks)
        ):
            raise ValueError("Document support length/mask mismatch")

    @cached_property
    def _eligible(self):
        return np.asarray(self.eligible, dtype=bool)

    @cached_property
    def _positions(self):
        return None if self.positions is None else np.asarray(self.positions, dtype=np.int64)

    @cached_property
    def _ordered(self):
        indices = np.flatnonzero(self._eligible)
        if self._positions is not None:
            indices = indices[np.argsort(self._positions[indices], kind="stable")]
        return indices

    @cached_property
    def _ordered_positions(self):
        return None if self._positions is None else self._positions[self._ordered]

    def fingerprint(self):
        return hashlib.sha256(json.dumps([
            self.eligible, self.positions, self.max_distance,
            self.document_masks, self.allow_self, self.simple_edges
        ], separators=(",", ":")).encode()).hexdigest()

    def targets(self, source, candidates):
        candidates = np.asarray(candidates, dtype=np.int64)
        if not self.eligible[source]:
            return candidates[:0]
        keep = self._eligible[candidates].copy()
        if not self.allow_self:
            keep &= candidates != source
        if self.max_distance is not None:
            keep &= np.abs(self._positions[candidates]-self._positions[source]) <= self.max_distance
        if self.document_masks is not None:
            m = self.document_masks[source]
            keep &= np.fromiter((bool(m & self.document_masks[int(t)]) for t in candidates),
                                dtype=bool, count=len(candidates))
        return candidates[keep]

    def candidate_pool(self, source):
        indices = self._ordered
        if self.max_distance is not None:
            p = self._positions[source]
            ordered_positions = self._ordered_positions
            start = np.searchsorted(ordered_positions, p-self.max_distance, side="left")
            stop = np.searchsorted(ordered_positions, p+self.max_distance, side="right")
            indices = indices[start:stop]
        return self.targets(source, indices)

    def accepts(self, graph):
        if graph.vertex_count != len(self.eligible):
            raise ValueError("Support vertex count mismatch")
        if self.simple_edges and graph.edge_count:
            # One directed edge per typed lexical pair. Use lexsort, not a
            # potentially overflowing packed N*N*R integer key.
            order = np.lexsort((graph.target, graph.source, graph.relation))
            a,b = order[:-1],order[1:]
            if np.any((graph.source[a]==graph.source[b]) &
                      (graph.target[a]==graph.target[b]) &
                      (graph.relation[a]==graph.relation[b])):
                return False
        for start in range(0, graph.edge_count, 65536):
            s = graph.source[start:start+65536]
            t = graph.target[start:start+65536]
            if not np.all(self._eligible[s] & self._eligible[t]):
                return False
            if not self.allow_self and np.any(s == t):
                return False
            if self.max_distance is not None and np.any(
                np.abs(self._positions[s]-self._positions[t]) > self.max_distance
            ):
                return False
            if self.document_masks is not None and any(
                not (self.document_masks[int(u)] & self.document_masks[int(v)])
                for u,v in zip(s,t)
            ):
                return False
        return True
