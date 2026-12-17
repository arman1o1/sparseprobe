"""Unit tests for the pure-Python BM25 RAG baseline evaluator."""

from __future__ import annotations

import pytest

from sparseprobe.probes import generate_global_audit_probe, generate_semantic_link_probe
from sparseprobe.rag_baseline import evaluate_bm25_recall
from sparseprobe.schema import SparseProbeError


def test_bm25_struggles_on_zero_lexical_semantic_link() -> None:
    for seed in (484, 501, 518, 535):
        probe = generate_semantic_link_probe(
            128_000 if seed == 484 else 16384, seed=seed, depth_fraction=0.55
        )
        recall = evaluate_bm25_recall(probe, chunk_chars=1200, top_k=8)
        assert 0.0 <= recall <= 1.0
        assert recall == 0.0


def test_bm25_recall_is_bounded_on_global_audit() -> None:
    probe = generate_global_audit_probe(16384, seed=9, violation_count=6)
    recall = evaluate_bm25_recall(probe, chunk_chars=1200, top_k=3)
    assert 0.0 <= recall <= 1.0
    assert recall < 1.0


def test_bm25_line_aware_chunking_recovers_all_needles_for_large_top_k() -> None:
    probe = generate_global_audit_probe(16384, seed=0, violation_count=6)
    assert evaluate_bm25_recall(probe, chunk_chars=1600, top_k=100_000) == 1.0

    with pytest.raises(SparseProbeError):
        evaluate_bm25_recall(probe, k1=float("nan"))
    with pytest.raises(SparseProbeError):
        evaluate_bm25_recall(probe, b=1.5)
