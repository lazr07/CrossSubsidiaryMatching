"""The interfaces import cleanly and a trivial in-memory index honours isolation."""

import numpy as np

from csm.matching.interfaces import SearchHit, VectorIndex


class _ToyIndex:
    """Minimal VectorIndex used only to validate the contract shape."""

    def __init__(self) -> None:
        self._items: list[tuple[str, str, np.ndarray]] = []

    def add(self, item_ids, vectors, entity_id):
        for i, v in zip(item_ids, vectors, strict=True):
            self._items.append((i, entity_id, v))

    def search(self, query, k, visible_entities):
        hits = [
            SearchHit(i, e, float(v @ query)) for i, e, v in self._items if e in visible_entities
        ]
        return sorted(hits, key=lambda h: -h.score)[:k]

    def persist(self, path):
        pass

    def load(self, path):
        pass

    def __len__(self):
        return len(self._items)


def test_toy_index_satisfies_protocol_and_isolation():
    idx: VectorIndex = _ToyIndex()
    rng = np.random.default_rng(0)
    idx.add(["a1", "a2"], rng.random((2, 4)), "A")
    idx.add(["b1"], rng.random((1, 4)), "B")
    hits = idx.search(rng.random(4), k=5, visible_entities=frozenset({"A"}))
    assert hits and all(h.entity_id == "A" for h in hits)
    assert len(idx) == 3
