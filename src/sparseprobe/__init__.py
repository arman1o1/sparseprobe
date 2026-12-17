"""sparseprobe – Adversarial sparse-attention vs. retrieval stress-test suite (128K to 4M+ tokens)."""

from sparseprobe.probes import (
    PROBE_FAMILIES,
    generate_global_audit_probe,
    generate_multihop_chain_probe,
    generate_probe,
    generate_semantic_link_probe,
    generate_state_drift_probe,
    verify_answer,
)
from sparseprobe.rag_baseline import evaluate_bm25_recall
from sparseprobe.report import render_markdown_report, render_svg_heatmap, summarize_records
from sparseprobe.runner import RunnerConfig, load_completed_records, run_suite
from sparseprobe.schema import ProbeRunRecord, ProbeSpec, SparseProbeError, VerificationResult

__version__ = "0.1.0"

__all__ = [
    "PROBE_FAMILIES",
    "ProbeRunRecord",
    "ProbeSpec",
    "RunnerConfig",
    "SparseProbeError",
    "VerificationResult",
    "__version__",
    "evaluate_bm25_recall",
    "generate_global_audit_probe",
    "generate_multihop_chain_probe",
    "generate_probe",
    "generate_semantic_link_probe",
    "generate_state_drift_probe",
    "load_completed_records",
    "render_markdown_report",
    "render_svg_heatmap",
    "run_suite",
    "summarize_records",
    "verify_answer",
]
