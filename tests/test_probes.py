"""Unit tests for procedural probe generation and deterministic verification."""

from __future__ import annotations

import json

import pytest

from sparseprobe.probes import (
    PROBE_FAMILIES,
    generate_global_audit_probe,
    generate_multihop_chain_probe,
    generate_probe,
    generate_semantic_link_probe,
    generate_state_drift_probe,
    verify_answer,
)
from sparseprobe.schema import SparseProbeError


@pytest.mark.parametrize("family", PROBE_FAMILIES)
def test_probe_determinism_and_structure(family: str) -> None:
    p1 = generate_probe(family, 4096, seed=42, depth_fraction=0.6)
    p2 = generate_probe(family, 4096, seed=42, depth_fraction=0.6)
    assert p1 == p2
    assert p1.family == family
    assert p1.estimated_tokens > 3000
    assert len(p1.needle_snippets) >= 1
    for snippet in p1.needle_snippets:
        assert snippet in p1.prompt


def test_global_audit_verifier_exact_partial_and_false_positive() -> None:
    probe = generate_global_audit_probe(4096, seed=11, violation_count=4)
    gt = probe.ground_truth
    assert len(gt) == 4

    exact = verify_answer(probe, json.dumps({"incident_ids": list(reversed(gt))}))
    assert exact.passed is True
    assert exact.score == 1.0
    assert exact.failure_mode is None

    partial = verify_answer(probe, json.dumps({"incident_ids": gt[:2]}))
    assert partial.passed is False
    assert 0.6 < partial.score < 0.7
    assert partial.failure_mode == "partial_recall_missed_violations"

    fp = verify_answer(probe, json.dumps({"incident_ids": [*gt, "DEC-99-01"]}))
    assert fp.passed is False
    assert fp.failure_mode == "false_positive_near_miss_decoys"


def test_state_drift_verifier_detects_recency_void_trap() -> None:
    probe = generate_state_drift_probe(4096, seed=23, updates=6)
    gt = probe.ground_truth
    voided = probe.metadata["voided_last_value"]

    ok = verify_answer(probe, json.dumps(gt))
    assert ok.passed is True
    assert ok.score == 1.0

    trap = verify_answer(probe, json.dumps({"active_rev": "v6", "active_value": voided}))
    assert trap.passed is False
    assert trap.score == 0.0
    assert trap.failure_mode == "recency_trap_ignored_void"


def test_semantic_link_and_multihop_verifiers() -> None:
    sem = generate_semantic_link_probe(4096, seed=31, depth_fraction=0.72)
    assert verify_answer(sem, f'```json\n{{"code": "{sem.ground_truth}"}}\n```').passed is True
    bad = verify_answer(sem, '{"code": "NOT_THE_ANSWER_COBALT-FERN-111"}')
    assert bad.passed is False
    assert bad.failure_mode == "decoy_or_wrong_code"

    mh = generate_multihop_chain_probe(4096, seed=37)
    assert verify_answer(mh, json.dumps({"token": mh.ground_truth})).passed is True
    assert verify_answer(mh, "").failure_mode == "empty_response"


def test_invalid_inputs_raise_sparseprobe_error() -> None:
    with pytest.raises(SparseProbeError):
        generate_probe("nonexistent", 4096, seed=1)
    with pytest.raises(SparseProbeError):
        generate_semantic_link_probe(4096, seed=1, depth_fraction=float("nan"))
    with pytest.raises(SparseProbeError):
        generate_global_audit_probe(100, seed=1)


def test_json_precedence_nested_objects_and_fallback_order() -> None:
    sem = generate_semantic_link_probe(4096, seed=32, depth_fraction=0.5)
    # Nested object inside fenced block followed by prose {braces}
    raw = (
        f'```json\n{{"meta": {{"k": 1}}, "code": "{sem.ground_truth}"}}\n```\n'
        'Note: ignore {invalid_note} or {"code": "WRONG-CODE-999"} in prose.'
    )
    assert verify_answer(sem, raw).passed is True

    # Plain-text fallback takes the final non-decoy code rather than rejected decoy
    prose = f"Rejected NOT_THE_ANSWER_COBALT-FERN-111; the final code is {sem.ground_truth}."
    assert verify_answer(sem, prose).passed is True

    drift = generate_state_drift_probe(4096, seed=24, updates=6)
    gt = drift.ground_truth
    assert gt["active_value"] != drift.metadata["voided_last_value"]
    wrong_rev = verify_answer(
        drift, json.dumps({"active_rev": "v1", "active_value": gt["active_value"]})
    )
    assert wrong_rev.passed is False
    assert wrong_rev.score == 0.5
    assert wrong_rev.failure_mode == "wrong_revision_number"

    drift_prose = f"Earlier was v1 AMBER-ORBIT-111, then final active is {gt['active_rev']} {gt['active_value']}."
    assert verify_answer(drift, drift_prose).passed is True
