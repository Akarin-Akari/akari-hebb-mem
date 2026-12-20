"""Unit tests for MemorySearcher RRF fusion and channel toggles."""

from __future__ import annotations

from hebb.models.memory import Memory
from hebb.retrieval.searcher import MemorySearcher


def _mem(mid: str, content: str = "sample") -> Memory:
    return Memory(id=mid, content=content, partition_id="mem_semantic")


def test_fuse_rrf_empty_lists() -> None:
    assert MemorySearcher._fuse_rrf([], [], []) == {}


def test_fuse_rrf_accumulates_across_channels_and_prefers_consensus() -> None:
    m1 = _mem("m1", "consensus hit")
    m2 = _mem("m2", "vector only")
    m3 = _mem("m3", "keyword only")

    fused = MemorySearcher._fuse_rrf(
        [(m2, 0.95), (m1, 0.80)],
        [(m3, 0.90), (m1, 0.75)],
        [(m1, 1.0)],
    )

    assert set(fused.keys()) == {"m1", "m2", "m3"}
    # m1 appears in all three channels, so its fused RRF score beats single-channel rank-1 hits.
    assert fused["m1"][1] > fused["m2"][1]
    assert fused["m1"][1] > fused["m3"][1]


def test_fuse_rrf_normalizes_scores_within_unit_interval() -> None:
    m1 = _mem("m1")
    fused = MemorySearcher._fuse_rrf([(m1, 1.0)], [(m1, 1.0)], [(m1, 1.0)], [(m1, 1.0)])
    score = fused["m1"][1]
    assert 0.0 < score <= 1.0
