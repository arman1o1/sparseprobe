"""Async OpenAI Responses / Chat Completions runner with streaming TTFT, TPM pacing & JSONL checkpointing."""

from __future__ import annotations

import asyncio
import json
import math
import os
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from sparseprobe.probes import verify_answer
from sparseprobe.rag_baseline import evaluate_bm25_recall
from sparseprobe.schema import (
    ProbeRunRecord,
    ProbeSpec,
    SparseProbeError,
    safe_json_dumps,
    safe_json_loads,
    validate_finite_float,
    validate_positive_int,
)

DEFAULT_BASE_URL = "https://api.subq.ai/v1"
DEFAULT_MODEL = "subq-savant-1.4"
DEFAULT_USER_AGENT = "sparseprobe/0.1.0"


class _SlidingWindowTpmLimiter:
    """Async sliding-window input-tokens-per-minute (TPM) pacer."""

    def __init__(self, tpm_limit: int, window_seconds: float = 61.0) -> None:
        self._limit = tpm_limit
        self._window = window_seconds
        self._events: deque[tuple[float, int]] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self, estimated_tokens: int) -> None:
        cost = min(max(1, estimated_tokens), self._limit)
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._events and now - self._events[0][0] >= self._window:
                    self._events.popleft()
                used = sum(tok for _, tok in self._events)
                if used + cost <= self._limit or not self._events:
                    self._events.append((now, cost))
                    return
                wait_for = max(0.5, self._window - (now - self._events[0][0]) + 0.5)
            await asyncio.sleep(wait_for)


@dataclass(frozen=True)
class RunnerConfig:
    """Configuration for executing a suite of probes against an OpenAI-compatible API."""

    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL
    api_key: str | None = None
    api_mode: str = "responses"  # "responses" | "chat"
    reasoning_effort: str = "low"  # "low" | "high" | "max" | "none"
    concurrency: int = 4
    tpm_limit: int | None = None
    timeout_seconds: float = 300.0
    max_retries: int = 4
    stream: bool = True
    store: bool = False
    compute_bm25: bool = True
    bm25_top_k: int = 8
    user_agent: str = DEFAULT_USER_AGENT

    def validate(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise SparseProbeError("model must be a non-empty string")
        if not isinstance(self.reasoning_effort, str) or not self.reasoning_effort.strip():
            raise SparseProbeError("reasoning_effort must be a non-empty string")
        if not isinstance(self.base_url, str) or not self.base_url.startswith(
            ("http://", "https://")
        ):
            raise SparseProbeError(
                f"base_url must start with http:// or https://, got {self.base_url!r}"
            )
        validate_positive_int(self.concurrency, "concurrency", min_value=1)
        if self.tpm_limit is not None:
            validate_positive_int(self.tpm_limit, "tpm_limit", min_value=1000)
        validate_finite_float(self.timeout_seconds, "timeout_seconds", min_value=1.0)
        validate_positive_int(self.max_retries, "max_retries", min_value=0)
        validate_positive_int(self.bm25_top_k, "bm25_top_k", min_value=1)
        if self.api_mode not in ("responses", "chat"):
            raise SparseProbeError(f"api_mode must be 'responses' or 'chat', got {self.api_mode!r}")


def _extract_responses_text(payload: dict[str, Any]) -> str:
    """Extract assistant output text from an OpenAI Responses API JSON payload."""
    if isinstance(payload.get("output_text"), str):
        return payload["output_text"]
    parts: list[str] = []
    for item in payload.get("output", []) or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "message":
            for block in item.get("content", []) or []:
                if isinstance(block, dict) and block.get("type") in ("output_text", "text"):
                    text = block.get("text")
                    if isinstance(text, str):
                        parts.append(text)
    return "".join(parts)


def _extract_responses_usage(usage: dict[str, Any] | None) -> tuple[int, int, int, int, int]:
    """Return (input_tokens, cached_tokens, output_tokens, reasoning_tokens, total_tokens)."""
    if not isinstance(usage, dict):
        return (0, 0, 0, 0, 0)
    inp = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    out = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    tot = int(usage.get("total_tokens") or (inp + out))
    inp_details = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached = int(inp_details.get("cached_tokens") or 0) if isinstance(inp_details, dict) else 0
    reasoning = (
        int(out_details.get("reasoning_tokens") or 0) if isinstance(out_details, dict) else 0
    )
    return (inp, cached, out, reasoning, tot)


async def _call_responses_api(
    client: httpx.AsyncClient,
    probe: ProbeSpec,
    config: RunnerConfig,
) -> tuple[str, tuple[int, int, int, int, int], float | None, float]:
    body: dict[str, Any] = {
        "model": config.model,
        "input": probe.prompt,
        "store": config.store,
        "stream": config.stream,
    }
    if config.reasoning_effort and config.reasoning_effort != "none":
        body["reasoning"] = {"effort": config.reasoning_effort}

    t0 = time.perf_counter()
    ttft: float | None = None

    if config.stream:
        deltas: list[str] = []
        completed_payload: dict[str, Any] | None = None
        async with client.stream("POST", "/responses", json=body) as resp:
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:500]
                raise httpx.HTTPStatusError(
                    f"HTTP {resp.status_code}: {err_body}",
                    request=resp.request,
                    response=resp,
                )
            async for line in resp.aiter_lines():
                if not line or not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if not raw or raw == "[DONE]":
                    continue
                try:
                    ev = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if not isinstance(ev, dict):
                    continue
                et = ev.get("type", "")
                if et in ("error", "response.failed", "response.incomplete"):
                    err_info = ev.get("error") or ev.get("response") or ev
                    raise httpx.RemoteProtocolError(
                        f"SSE stream error event {et!r}: {str(err_info)[:300]}",
                        request=resp.request,
                    )
                if ttft is None and et in (
                    "response.output_text.delta",
                    "response.output_item.added",
                    "response.reasoning_summary_text.delta",
                ):
                    ttft = time.perf_counter() - t0
                if et == "response.output_text.delta" and isinstance(ev.get("delta"), str):
                    deltas.append(ev["delta"])
                elif et == "response.completed" and isinstance(ev.get("response"), dict):
                    completed_payload = ev["response"]

        total_s = time.perf_counter() - t0
        if completed_payload is None:
            raise httpx.RemoteProtocolError(
                "SSE stream terminated without a response.completed event"
            )
        text = _extract_responses_text(completed_payload) or "".join(deltas)
        usage = _extract_responses_usage(completed_payload.get("usage"))
        return text, usage, ttft, total_s

    resp = await client.post("/responses", json=body)
    resp.raise_for_status()
    total_s = time.perf_counter() - t0
    payload = resp.json()
    if not isinstance(payload, dict):
        raise httpx.RemoteProtocolError(
            f"Expected JSON object from /responses, got {type(payload).__name__}"
        )
    text = _extract_responses_text(payload)
    usage = _extract_responses_usage(payload.get("usage"))
    return text, usage, total_s, total_s


async def _call_chat_api(
    client: httpx.AsyncClient,
    probe: ProbeSpec,
    config: RunnerConfig,
) -> tuple[str, tuple[int, int, int, int, int], float | None, float]:
    body: dict[str, Any] = {
        "model": config.model,
        "messages": [{"role": "user", "content": probe.prompt}],
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = await client.post("/chat/completions", json=body)
    resp.raise_for_status()
    total_s = time.perf_counter() - t0
    payload = resp.json()
    if not isinstance(payload, dict):
        raise httpx.RemoteProtocolError(
            f"Expected JSON object from /chat/completions, got {type(payload).__name__}"
        )
    choices = payload.get("choices") or []
    text = ""
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get("message") or {}
        if isinstance(msg, dict):
            content = msg.get("content")
            if isinstance(content, str):
                text = content
            elif isinstance(content, list):
                parts = [
                    blk.get("text", "")
                    for blk in content
                    if isinstance(blk, dict) and isinstance(blk.get("text"), str)
                ]
                text = "".join(parts)
    usage = _extract_responses_usage(payload.get("usage"))
    return text, usage, total_s, total_s


def _is_retryable_exception(exc: Exception) -> bool:
    """Return True only for transient transport, stream, rate-limit, or 5xx errors."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code in (408, 409, 429) or code >= 500
    if isinstance(exc, (httpx.UnsupportedProtocol, httpx.InvalidURL, SparseProbeError)):
        return False
    return isinstance(exc, (httpx.HTTPError, json.JSONDecodeError))


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Compute backoff delay, honoring Retry-After and 60s TPM windows on HTTP 429."""
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        retry_after = exc.response.headers.get("retry-after")
        if retry_after:
            try:
                parsed = float(retry_after)
                if math.isfinite(parsed) and parsed > 0:
                    return min(90.0, parsed + 1.0)
            except ValueError:
                pass
        return min(65.0, 20.0 * (attempt + 1))
    return min(25.0, 2.0 ** (attempt + 1))


async def run_single_probe(
    client: httpx.AsyncClient,
    probe: ProbeSpec,
    config: RunnerConfig,
    *,
    bm25_recall: float | None = None,
    tpm_limiter: _SlidingWindowTpmLimiter | None = None,
) -> ProbeRunRecord:
    """Execute one probe with retries and return a verified ProbeRunRecord."""
    last_error: str | None = None
    call_result: tuple[str, tuple[int, int, int, int, int], float | None, float] | None = None

    for attempt in range(config.max_retries + 1):
        try:
            if tpm_limiter is not None:
                await tpm_limiter.acquire(int(probe.estimated_tokens * 1.15))
            if config.api_mode == "responses":
                call_result = await _call_responses_api(client, probe, config)
            else:
                call_result = await _call_chat_api(client, probe, config)
            break
        except Exception as exc:  # noqa: BLE001
            last_error = f"{type(exc).__name__}: {str(exc)[:300]}"
            if attempt < config.max_retries and _is_retryable_exception(exc):
                await asyncio.sleep(_retry_delay_seconds(exc, attempt))
                continue
            break

    if call_result is not None:
        raw_text, usage, ttft, total_s = call_result
        verdict = verify_answer(probe, raw_text)
        inp, cached, out, reasoning, tot = usage
        return ProbeRunRecord(
            probe_id=probe.probe_id,
            family=probe.family,
            model=config.model,
            reasoning_effort=config.reasoning_effort,
            target_tokens=probe.target_tokens,
            estimated_tokens=probe.estimated_tokens,
            seed=probe.seed,
            depth_fraction=probe.depth_fraction,
            status="ok",
            passed=verdict.passed,
            score=verdict.score,
            failure_mode=verdict.failure_mode,
            expected=verdict.expected,
            extracted=verdict.extracted,
            raw_answer=raw_text[:2000],
            input_tokens=inp,
            cached_tokens=cached,
            output_tokens=out,
            reasoning_tokens=reasoning,
            total_tokens=tot,
            ttft_seconds=round(ttft, 3) if ttft is not None else None,
            total_seconds=round(total_s, 3),
            bm25_recall=bm25_recall,
            error_message=None,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    return ProbeRunRecord(
        probe_id=probe.probe_id,
        family=probe.family,
        model=config.model,
        reasoning_effort=config.reasoning_effort,
        target_tokens=probe.target_tokens,
        estimated_tokens=probe.estimated_tokens,
        seed=probe.seed,
        depth_fraction=probe.depth_fraction,
        status="error",
        passed=False,
        score=0.0,
        failure_mode="api_error",
        expected=probe.ground_truth,
        extracted=None,
        raw_answer="",
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        total_tokens=0,
        ttft_seconds=None,
        total_seconds=0.0,
        bm25_recall=bm25_recall,
        error_message=last_error,
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
    )


def load_completed_records(jsonl_path: Path) -> list[ProbeRunRecord]:
    """Load existing JSONL run records with BOM-safe UTF-8 decoding."""
    if not jsonl_path.exists():
        return []
    records: list[ProbeRunRecord] = []
    with jsonl_path.open("r", encoding="utf-8-sig") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = safe_json_loads(stripped)
                records.append(ProbeRunRecord.from_dict(data))
            except (SparseProbeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                raise SparseProbeError(
                    f"Malformed JSONL record at {jsonl_path}:{line_no}: {exc}"
                ) from exc
    return records


async def run_suite(
    probes: Sequence[ProbeSpec],
    config: RunnerConfig,
    *,
    output_jsonl: Path | None = None,
    resume: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
    on_record: Callable[[ProbeRunRecord], None] | None = None,
) -> list[ProbeRunRecord]:
    """Execute a suite of probes concurrently with crash-safe JSONL checkpointing."""
    config.validate()
    api_key = config.api_key or os.environ.get("SUBQ_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key and transport is None:
        raise SparseProbeError(
            "API key missing. Set SUBQ_API_KEY (or OPENAI_API_KEY) or pass --api-key."
        )

    existing: list[ProbeRunRecord] = []
    completed_keys: set[tuple[str, str, str]] = set()
    if output_jsonl is not None and resume and output_jsonl.exists():
        existing = load_completed_records(output_jsonl)
        for rec in existing:
            if rec.status == "ok":
                completed_keys.add((rec.probe_id, rec.model, rec.reasoning_effort))

    pending = [
        p
        for p in probes
        if (p.probe_id, config.model, config.reasoning_effort) not in completed_keys
    ]
    if not pending:
        return existing

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if not resume:
            output_jsonl.write_text("", encoding="utf-8", newline="\n")

    headers = {
        "Authorization": f"Bearer {api_key or 'mock-key'}",
        "Content-Type": "application/json",
        "User-Agent": config.user_agent,
    }
    sem = asyncio.Semaphore(config.concurrency)
    tpm_limiter = _SlidingWindowTpmLimiter(config.tpm_limit) if config.tpm_limit else None
    file_lock = asyncio.Lock()
    new_records: list[ProbeRunRecord] = []

    async with httpx.AsyncClient(
        base_url=config.base_url.rstrip("/"),
        headers=headers,
        timeout=httpx.Timeout(config.timeout_seconds, connect=30.0),
        transport=transport,
    ) as client:

        async def _worker(probe: ProbeSpec) -> ProbeRunRecord:
            async with sem:
                bm25 = (
                    await asyncio.to_thread(evaluate_bm25_recall, probe, top_k=config.bm25_top_k)
                    if config.compute_bm25
                    else None
                )
                record = await run_single_probe(
                    client,
                    probe,
                    config,
                    bm25_recall=bm25,
                    tpm_limiter=tpm_limiter,
                )
            async with file_lock:
                new_records.append(record)
                if output_jsonl is not None:
                    with output_jsonl.open("a", encoding="utf-8", newline="\n") as handle:
                        handle.write(safe_json_dumps(record.to_dict()) + "\n")
                if on_record is not None:
                    on_record(record)
            return record

        tasks = [asyncio.create_task(_worker(p)) for p in pending]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    return existing + new_records
