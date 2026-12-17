"""Unit tests for the async API runner with mock httpx transports."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from sparseprobe.probes import generate_semantic_link_probe
from sparseprobe.runner import (
    RunnerConfig,
    _retry_delay_seconds,
    _SlidingWindowTpmLimiter,
    load_completed_records,
    run_suite,
)
from sparseprobe.schema import SparseProbeError


def test_runner_responses_streaming_and_resume(tmp_path: Path) -> None:
    probe = generate_semantic_link_probe(2048, seed=5, depth_fraction=0.5)
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        assert request.url.path == "/v1/responses"
        completed = {
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({"code": probe.ground_truth}),
                            }
                        ],
                    }
                ],
                "usage": {
                    "input_tokens": 2100,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 25,
                    "output_tokens_details": {"reasoning_tokens": 18},
                    "total_tokens": 2125,
                },
            },
        }
        sse = (
            f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': '{'})}\n\n"
            f"data: {json.dumps(completed)}\n\n"
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, content=sse.encode("utf-8"))

    out_jsonl = tmp_path / "runs.jsonl"
    cfg = RunnerConfig(stream=True, compute_bm25=True, max_retries=0, tpm_limit=100_000)
    records = asyncio.run(
        run_suite([probe], cfg, output_jsonl=out_jsonl, transport=httpx.MockTransport(handler))
    )
    assert calls["count"] == 1
    assert len(records) == 1
    assert records[0].passed is True
    assert records[0].input_tokens == 2100
    assert records[0].reasoning_tokens == 18
    assert records[0].ttft_seconds is not None

    # Resume should skip already completed probe
    records2 = asyncio.run(
        run_suite(
            [probe],
            cfg,
            output_jsonl=out_jsonl,
            resume=True,
            transport=httpx.MockTransport(handler),
        )
    )
    assert calls["count"] == 1
    assert len(records2) == 1


def test_runner_chat_completions_mode_and_bom_loading(tmp_path: Path) -> None:
    probe = generate_semantic_link_probe(2048, seed=12, depth_fraction=0.4)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps({"code": probe.ground_truth})}}],
                "usage": {"prompt_tokens": 2050, "completion_tokens": 12, "total_tokens": 2062},
            },
        )

    out_jsonl = tmp_path / "chat_runs.jsonl"
    cfg = RunnerConfig(api_mode="chat", stream=False, compute_bm25=False, max_retries=0)
    records = asyncio.run(
        run_suite([probe], cfg, output_jsonl=out_jsonl, transport=httpx.MockTransport(handler))
    )
    assert records[0].passed is True
    assert records[0].total_tokens == 2062

    # Rewrite with UTF-8 BOM and verify BOM-safe loader succeeds
    raw = out_jsonl.read_text(encoding="utf-8")
    out_jsonl.write_bytes(b"\xef\xbb\xbf" + raw.encode("utf-8"))
    loaded = load_completed_records(out_jsonl)
    assert len(loaded) == 1
    assert loaded[0].probe_id == probe.probe_id


def test_tpm_limiter_and_429_retry_after() -> None:
    limiter = _SlidingWindowTpmLimiter(tpm_limit=10_000, window_seconds=0.05)

    async def _run() -> None:
        await limiter.acquire(6_000)
        await limiter.acquire(3_000)

    asyncio.run(_run())

    req = httpx.Request("POST", "https://api.subq.ai/v1/responses")
    resp = httpx.Response(429, headers={"Retry-After": "12"}, request=req)
    exc = httpx.HTTPStatusError("rate limited", request=req, response=resp)
    assert _retry_delay_seconds(exc, 0) == 13.0


def test_runner_config_validation() -> None:
    with pytest.raises(SparseProbeError):
        RunnerConfig(timeout_seconds=float("inf")).validate()
    with pytest.raises(SparseProbeError):
        RunnerConfig(api_mode="invalid").validate()
    with pytest.raises(SparseProbeError):
        RunnerConfig(tpm_limit=100).validate()
    with pytest.raises(SparseProbeError):
        RunnerConfig(model="").validate()
    with pytest.raises(SparseProbeError):
        RunnerConfig(base_url="ftp://example.com").validate()


def test_runner_sse_incomplete_stream_retries_and_errors(tmp_path: Path) -> None:
    probe = generate_semantic_link_probe(2048, seed=8, depth_fraction=0.5)
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        # Stream ends without response.completed event
        sse = f"data: {json.dumps({'type': 'response.output_text.delta', 'delta': '{'})}\n\n"
        return httpx.Response(200, content=sse.encode("utf-8"))

    cfg = RunnerConfig(stream=True, compute_bm25=False, max_retries=1, timeout_seconds=5.0)
    records = asyncio.run(
        run_suite(
            [probe],
            cfg,
            output_jsonl=tmp_path / "err.jsonl",
            transport=httpx.MockTransport(handler),
        )
    )
    assert calls["count"] == 2
    assert len(records) == 1
    assert records[0].status == "error"
    assert records[0].failure_mode == "api_error"


def test_runner_non_retryable_401_and_no_resume_overwrite(tmp_path: Path) -> None:
    probe = generate_semantic_link_probe(2048, seed=9, depth_fraction=0.5)
    calls = {"count": 0}

    def err_handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(401, json={"error": "unauthorized"})

    cfg = RunnerConfig(stream=False, compute_bm25=False, max_retries=3)
    records = asyncio.run(run_suite([probe], cfg, transport=httpx.MockTransport(err_handler)))
    assert calls["count"] == 1
    assert records[0].status == "error"

    def ok_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": json.dumps({"code": probe.ground_truth})}
                            ]
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
            },
        )

    out = tmp_path / "overwrite.jsonl"
    chat_cfg = RunnerConfig(api_mode="chat", stream=False, compute_bm25=False, max_retries=0)
    asyncio.run(
        run_suite(
            [probe],
            chat_cfg,
            output_jsonl=out,
            resume=False,
            transport=httpx.MockTransport(ok_handler),
        )
    )
    asyncio.run(
        run_suite(
            [probe],
            chat_cfg,
            output_jsonl=out,
            resume=False,
            transport=httpx.MockTransport(ok_handler),
        )
    )
    assert len(load_completed_records(out)) == 1

    # Different model in same file should not be skipped when resume=True
    chat_cfg2 = RunnerConfig(
        model="other-model", api_mode="chat", stream=False, compute_bm25=False, max_retries=0
    )
    recs2 = asyncio.run(
        run_suite(
            [probe],
            chat_cfg2,
            output_jsonl=out,
            resume=True,
            transport=httpx.MockTransport(ok_handler),
        )
    )
    assert len(recs2) == 2


def test_load_completed_records_rejects_nan_and_bad_types(tmp_path: Path) -> None:
    bad_nan = tmp_path / "nan.jsonl"
    bad_nan.write_text(
        '{"probe_id":"p1","family":"semantic_link","model":"m","target_tokens":512,"seed":1,"score":NaN,"passed":true}\n',
        encoding="utf-8",
    )
    with pytest.raises(SparseProbeError):
        load_completed_records(bad_nan)

    bad_bool = tmp_path / "bool.jsonl"
    bad_bool.write_text(
        '{"probe_id":"p1","family":"semantic_link","model":"m","target_tokens":512,"seed":1,"score":1.0,"passed":"false"}\n',
        encoding="utf-8",
    )
    with pytest.raises(SparseProbeError):
        load_completed_records(bad_bool)
