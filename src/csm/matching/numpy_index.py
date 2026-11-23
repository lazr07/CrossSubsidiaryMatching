"""Exact nearest-neighbour index in NumPy with per-entity isolation (ADR-004, ADR-005).

One float32 matrix per entity. A search touches only the matrices of the
entities in `visible_entities`, so isolation is a property of which arrays are
read, not of a filter applied afterwards. Vectors are L2-normalised on insert,
so the inner product is cosine similarity.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from csm.matching.interfaces import SearchHit


class NumpyFlatIndex:
    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._vectors: dict[str, np.ndarray] = {}  # entity_id -> (n, dim) float32
        self._ids: dict[str, list[str]] = {}  # entity_id -> item ids in row order
        self._seen: set[str] = set()

    # ------------------------------------------------------------------ add
    def add(self, item_ids: Sequence[str], vectors: np.ndarray, entity_id: str) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected shape (n, {self.dim}), got {vectors.shape}")
        if len(item_ids) != vectors.shape[0]:
            raise ValueError("item_ids and vectors length mismatch")
        dupes = self._seen.intersection(item_ids)
        if dupes:
            raise ValueError(f"duplicate item ids: {sorted(dupes)[:5]}")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if (norms == 0).any():
            raise ValueError("zero vector cannot be indexed")
        vectors = vectors / norms
        if entity_id in self._vectors:
            self._vectors[entity_id] = np.vstack([self._vectors[entity_id], vectors])
            self._ids[entity_id].extend(item_ids)
        else:
            self._vectors[entity_id] = vectors
            self._ids[entity_id] = list(item_ids)
        self._seen.update(item_ids)

    # --------------------------------------------------------------- search
    def search(
        self, query: np.ndarray, k: int, visible_entities: frozenset[str]
    ) -> list[SearchHit]:
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"query dim {q.shape[0]} != index dim {self.dim}")
        qn = np.linalg.norm(q)
        if qn == 0:
            return []
        q = q / qn
        hits: list[SearchHit] = []
        for eid in sorted(visible_entities):
            mat = self._vectors.get(eid)
            if mat is None or k <= 0:
                continue
            scores = mat @ q
            top = min(k, scores.shape[0])
            part = np.argpartition(-scores, top - 1)[:top]
            ids = self._ids[eid]
            hits.extend(SearchHit(ids[i], eid, float(scores[i])) for i in part)
        hits.sort(key=lambda h: (-h.score, h.item_id))
        return hits[:k]

    # --------------------------------------------------------- persistence
    def persist(self, path: str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"dim": np.array([self.dim])}
        for eid, mat in self._vectors.items():
            payload[f"vec__{eid}"] = mat
            payload[f"ids__{eid}"] = np.array(self._ids[eid], dtype=object)
        np.savez(p, **payload, allow_pickle=True)

    def load(self, path: str) -> None:
        with np.load(path, allow_pickle=True) as data:
            dim = int(data["dim"][0])
            if dim != self.dim:
                raise ValueError(f"stored dim {dim} != index dim {self.dim}")
            self._vectors, self._ids, self._seen = {}, {}, set()
            for key in data.files:
                if key.startswith("vec__"):
                    eid = key[len("vec__"):]
                    self._vectors[eid] = data[key].astype(np.float32)
                    self._ids[eid] = [str(x) for x in data[f"ids__{eid}"]]
                    self._seen.update(self._ids[eid])

    # ---------------------------------------------------------------- misc
    def entities(self) -> frozenset[str]:
        return frozenset(self._vectors)

    def __len__(self) -> int:
        return sum(m.shape[0] for m in self._vectors.values())
