"""Component interfaces for the matching engine.

These two protocols are the seam that ADR-001 and ADR-004 rely on: the ranker
depends only on these, so an embedding model or a vector index can be replaced
without touching matching, explanation or API code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass(frozen=True)
class SearchHit:
    """One nearest-neighbour result."""

    item_id: str
    entity_id: str
    score: float  # similarity, higher is better


class EmbeddingProvider(Protocol):
    """Turns text into fixed-length float32 vectors.

    Implementations: SentenceTransformerProvider (MiniLM, BGE). A future
    implementation could call a hosted model; the ranker would not change.
    """

    @property
    def model_name(self) -> str: ...

    @property
    def model_version(self) -> str: ...

    @property
    def dim(self) -> int: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an array of shape (len(texts), dim), L2-normalised, dtype float32."""
        ...


class VectorIndex(Protocol):
    """Nearest-neighbour search with entity-level isolation.

    `search` must only ever return items whose entity_id is in `visible_entities`.
    That contract is what the negative isolation tests assert.
    """

    def add(self, item_ids: Sequence[str], vectors: np.ndarray, entity_id: str) -> None: ...

    def search(
        self, query: np.ndarray, k: int, visible_entities: frozenset[str]
    ) -> list[SearchHit]: ...

    def persist(self, path: str) -> None: ...

    def load(self, path: str) -> None: ...

    def __len__(self) -> int: ...
