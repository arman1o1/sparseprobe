"""Unit tests for report aggregation, Markdown rendering, and SVG heatmap output."""

from __future__ import annotations

from sparseprobe.report import render_markdown_report, render_svg_heatmap, summarize_records
from sparseprobe.schema import ProbeRunRecord, safe_json_dumps


def _make_record(
    probe_id: str,
    family: str,
    target_tokens: int,
    passed: bool,
    score: float,
    *,
    effort: str = "low",
    bm25: float = 0.0,
) -> ProbeRunRecord:
    return ProbeRunRecord(
        probe_id=probe_id,
        family=family,
        model="subq-savant-1.4",
        reasoning_effort=effort,
        target_tokens=target_tokens,
        estimated_tokens=target_tokens,
        seed=1,
        depth_fraction=0.5,
        status="ok",
        passed=passed,
        score=score,
        failure_mode=None if passed else "retrieval_or_reasoning_miss",
        expected="A",
        extracted="A" if passed else "B",
        raw_answer="{}",
        input_tokens=target_tokens,
        cached_tokens=0,
        output_tokens=50,
        reasoning_tokens=30,
        total_tokens=target_tokens + 50,
        ttft_seconds=12.5,
        total_seconds=15.0,
        bm25_recall=bm25,
    )


def test_summarize_empty_records_is_safe() -> None:
    summary = summarize_records([])
    assert summary["completed_runs"] == 0
    assert summary["overall"]["pass_rate"] is None
    assert safe_json_dumps(summary)
    md = render_markdown_report(summary)
    assert "No completed runs" in md
    svg = render_svg_heatmap(summary)
    assert svg.startswith("<svg")


def test_summarize_markdown_and_svg_content() -> None:
    records = [
        _make_record("p1", "global_audit", 128000, True, 1.0, bm25=0.17),
        _make_record("p2", "semantic_link", 1000000, False, 0.0, effort="high", bm25=0.0),
    ]
    summary = summarize_records(records)
    assert summary["tokens"]["input_tokens"] == 1_128_000
    assert summary["overall"]["pass_rate"] == 0.5
    md = render_markdown_report(summary)
    assert "global_audit" in md
    assert "semantic_link" in md
    assert "1.13M" in md
    svg = render_svg_heatmap(summary)
    assert "BM25 RAG" in svg
    assert "</svg>" in svg


def test_report_escapes_xml_control_chars_and_counts_errors() -> None:
    err_rec = ProbeRunRecord(
        probe_id="p_err",
        family="state_drift",
        model="bad<model>\x00|pipe",
        reasoning_effort="low",
        target_tokens=128000,
        estimated_tokens=128000,
        seed=1,
        depth_fraction=0.5,
        status="error",
        passed=False,
        score=0.0,
        failure_mode="api_error",
        expected="A",
        extracted=None,
        raw_answer="",
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        total_tokens=0,
        ttft_seconds=None,
        total_seconds=0.0,
    )
    ok_rec = _make_record("p_ok", "state_drift", 128000, False, 0.0)
    summary = summarize_records([ok_rec, err_rec])
    assert summary["error_runs"] == 1
    assert summary["completed_runs"] == 1
    md = render_markdown_report(summary)
    assert "\\|pipe" in md
    assert "Failure Mode Taxonomy" in md
    svg = render_svg_heatmap(summary, title='Title <tag> & "quote"\x07')
    assert "&lt;tag&gt;" in svg
    assert "\x00" not in svg
    assert "\x07" not in svg
