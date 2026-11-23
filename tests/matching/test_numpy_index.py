"""S1-7: NumpyFlatIndex honours the VectorIndex contract, especially isolation."""

import time

import numpy as np
import pytest

from csm.matching.interfaces import VectorIndex
from csm.matching.numpy_index import NumpyFlatIndex

DIM = 384


@pytest.fixture
def index() -> NumpyFlatIndex:
    rng = np.random.default_rng(0)
    idx = NumpyFlatIndex(DIM)
    for eid, n in (("UTA", 300), ("CBG", 200), ("KLUTCH", 100)):
        idx.add([f"{eid}-{i}" for i in range(n)], rng.normal(size=(n, DIM)), eid)
    return idx


def test_satisfies_protocol_and_counts(index):
    idx: VectorIndex = index
    assert len(idx) == 600 and index.entities() == {"UTA", "CBG", "KLUTCH"}


def test_isolation_negative(index):
    """The contract: never return an item from an entity outside visible_entities."""
    q = np.random.default_rng(1).normal(size=DIM)
    for visible in ({"UTA"}, {"CBG"}, {"UTA", "KLUTCH"}, set()):
        hits = index.search(q, k=50, visible_entities=frozenset(visible))
        assert {h.entity_id for h in hits} <= visible
        assert (len(hits) == 50) if visible else (hits == [])


def test_exact_search_matches_brute_force(index):
    rng = np.random.default_rng(2)
    q = rng.normal(size=DIM)
    hits = index.search(q, k=10, visible_entities=frozenset({"UTA", "CBG", "KLUTCH"}))
    # brute force over everything
    all_vecs, all_ids = [], []
    for eid in index.entities():
        all_vecs.append(index._vectors[eid])
        all_ids.extend(index._ids[eid])
    sims = np.vstack(all_vecs) @ (q / np.linalg.norm(q)).astype(np.float32)
    expected = [all_ids[i] for i in np.argsort(-sims)[:10]]
    assert [h.item_id for h in hits] == expected
    assert all(hits[i].score >= hits[i + 1].score for i in range(len(hits) - 1))


def test_self_query_is_top_hit(index):
    vec = index._vectors["CBG"][7]
    hits = index.search(vec, k=1, visible_entities=frozenset({"CBG"}))
    assert hits[0].item_id == "CBG-7" and hits[0].score == pytest.approx(1.0, abs=1e-5)


def test_persist_and_load_round_trip(index, tmp_path):
    path = str(tmp_path / "idx.npz")
    index.persist(path)
    loaded = NumpyFlatIndex(DIM)
    loaded.load(path)
    q = np.random.default_rng(3).normal(size=DIM)
    vis = frozenset({"UTA", "CBG", "KLUTCH"})
    assert len(loaded) == len(index)
    assert index.search(q, 20, vis) == loaded.search(q, 20, vis)


def test_input_validation():
    idx = NumpyFlatIndex(4)
    with pytest.raises(ValueError):
        idx.add(["a"], np.zeros((1, 3)), "E")  # wrong dim
    with pytest.raises(ValueError):
        idx.add(["a", "b"], np.ones((1, 4)), "E")  # length mismatch
    idx.add(["a"], np.ones((1, 4)), "E")
    with pytest.raises(ValueError):
        idx.add(["a"], np.ones((1, 4)), "E")  # duplicate id
    with pytest.raises(ValueError):
        idx.add(["z"], np.zeros((1, 4)), "E")  # zero vector
    with pytest.raises(ValueError):
        idx.search(np.ones(3), 1, frozenset({"E"}))  # wrong query dim


def test_latency_10k_under_50ms():
    rng = np.random.default_rng(4)
    idx = NumpyFlatIndex(DIM)
    for eid in ("A", "B", "C", "D", "E"):
        idx.add([f"{eid}-{i}" for i in range(2000)], rng.normal(size=(2000, DIM)), eid)
    q = rng.normal(size=DIM)
    vis = frozenset("ABCDE")
    idx.search(q, 200, vis)  # warm
    t0 = time.perf_counter()
    for _ in range(20):
        idx.search(q, 200, vis)
    per_query_ms = (time.perf_counter() - t0) / 20 * 1000
    assert per_query_ms < 50, f"{per_query_ms:.1f} ms"
