"""End-to-end CLI smoke tests for sparseprobe."""

from __future__ import annotations

import json
from pathlib import Path

from sparseprobe.cli import main
from sparseprobe.probes import generate_semantic_link_probe


def test_cli_generate_and_verify(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    rc = main(
        [
            "generate",
            "--families",
            "all",
            "--lengths",
            "4k,8k",
            "--seeds",
            "1",
            "-o",
            str(manifest_path),
        ]
    )
    assert rc == 0
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert data["probe_count"] == 8

    probe = generate_semantic_link_probe(4096, seed=55, depth_fraction=0.5)
    rc_ok = main(
        [
            "verify",
            "--family",
            "semantic_link",
            "--length",
            "4096",
            "--seed",
            "55",
            "--depth",
            "0.5",
            "--answer",
            json.dumps({"code": probe.ground_truth}),
        ]
    )
    assert rc_ok == 0

    rc_fail = main(
        [
            "verify",
            "--family",
            "semantic_link",
            "--length",
            "4096",
            "--seed",
            "55",
            "--depth",
            "0.5",
            "--answer",
            '{"code": "WRONG-CODE-000"}',
        ]
    )
    assert rc_fail == 1


def test_cli_rejects_nan_and_invalid_lengths() -> None:
    assert main(["generate", "--lengths", "nan"]) == 2
    assert main(["generate", "--families", "unknown_family"]) == 2
    assert (
        main(
            [
                "verify",
                "--family",
                "semantic_link",
                "--length",
                "4k,8k",
                "--seed",
                "1",
                "--answer",
                "{}",
            ]
        )
        == 2
    )
    assert main(["generate", "-o", "bad\x00path/out.json"]) == 2


def test_cli_report_handles_valid_and_missing_jsonl(tmp_path: Path) -> None:
    assert main(["report", str(tmp_path / "missing.jsonl")]) == 2

    jsonl = tmp_path / "runs.jsonl"
    jsonl.write_text(
        '{"probe_id":"p1","family":"semantic_link","model":"subq-savant-1.4","reasoning_effort":"low","target_tokens":128000,"estimated_tokens":128000,"seed":1,"depth_fraction":0.5,"status":"ok","passed":true,"score":1.0,"failure_mode":null,"expected":"A","extracted":"A","raw_answer":"{}","input_tokens":1000,"cached_tokens":0,"output_tokens":10,"reasoning_tokens":5,"total_tokens":1010,"ttft_seconds":1.2,"total_seconds":2.0,"bm25_recall":0.0}\n',
        encoding="utf-8",
    )
    md_out = tmp_path / "report.md"
    json_out = tmp_path / "summary.json"
    svg_out = tmp_path / "heatmap.svg"
    rc = main(
        [
            "report",
            str(jsonl),
            "--markdown",
            str(md_out),
            "--summary-json",
            str(json_out),
            "--svg",
            str(svg_out),
        ]
    )
    assert rc == 0
    assert md_out.is_file()
    assert json.loads(json_out.read_text(encoding="utf-8"))["completed_runs"] == 1
    assert svg_out.read_text(encoding="utf-8").startswith("<svg")
