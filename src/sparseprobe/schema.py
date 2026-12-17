"""Typed schemas, validation helpers, and JSON serialization for sparseprobe."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any


class SparseProbeError(ValueError):
    """Domain validation error raised by sparseprobe."""


def validate_finite_float(
    value: float,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float:
    """Validate that a numeric parameter is finite and within optional bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise SparseProbeError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise SparseProbeError(f"{name} must be finite, got {value!r}")
    if min_value is not None and result < min_value:
        raise SparseProbeError(f"{name} must be >= {min_value}, got {result}")
    if max_value is not None and result > max_value:
        raise SparseProbeError(f"{name} must be <= {max_value}, got {result}")
    return result


def validate_positive_int(value: int, name: str, *, min_value: int = 1) -> int:
    """Validate that an integer parameter is >= min_value."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise SparseProbeError(f"{name} must be an integer, got {type(value).__name__}")
    if value < min_value:
        raise SparseProbeError(f"{name} must be >= {min_value}, got {value}")
    return value


def _reject_nonfinite_constant(token: str) -> Any:
    raise SparseProbeError(f"Non-finite JSON constant is not allowed: {token!r}")


def safe_json_loads(raw: str) -> Any:
    """Deserialize strict JSON rejecting NaN and Infinity constants."""
    return json.loads(raw, parse_constant=_reject_nonfinite_constant)


def safe_json_dumps(obj: Any, *, indent: int | None = None) -> str:
    """Serialize to strict JSON with allow_nan=False."""
    return json.dumps(obj, indent=indent, allow_nan=False, sort_keys=False)


@dataclass(frozen=True)
class ProbeSpec:
    """A self-contained procedural long-context probe and its ground truth."""

    probe_id: str
    family: str
    target_tokens: int
    seed: int
    depth_fraction: float
    question: str
    prompt: str
    ground_truth: Any
    needle_snippets: tuple[str, ...]
    estimated_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_manifest_dict(self) -> dict[str, Any]:
        """Serialize probe metadata without the multi-megabyte prompt text."""
        return {
            "probe_id": self.probe_id,
            "family": self.family,
            "target_tokens": self.target_tokens,
            "seed": self.seed,
            "depth_fraction": self.depth_fraction,
            "question": self.question,
            "ground_truth": self.ground_truth,
            "needle_count": len(self.needle_snippets),
            "estimated_tokens": self.estimated_tokens,
            "metadata": self.metadata,
        }


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic grading outcome for a single model response."""

    passed: bool
    score: float
    extracted: Any
    expected: Any
    failure_mode: str | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProbeRunRecord:
    """Compact, crash-safe JSONL record for one executed probe."""

    probe_id: str
    family: str
    model: str
    reasoning_effort: str
    target_tokens: int
    estimated_tokens: int
    seed: int
    depth_fraction: float
    status: str  # "ok" | "error"
    passed: bool
    score: float
    failure_mode: str | None
    expected: Any
    extracted: Any
    raw_answer: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    ttft_seconds: float | None
    total_seconds: float
    bm25_recall: float | None = None
    error_message: str | None = None
    timestamp_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProbeRunRecord:
        if not isinstance(data, dict):
            raise SparseProbeError(f"Record must be a JSON object, got {type(data).__name__}")

        def _req_str(key: str) -> str:
            val = data.get(key)
            if not isinstance(val, str) or not val.strip():
                raise SparseProbeError(f"{key} must be a non-empty string")
            return val

        def _opt_str(key: str, default: str) -> str:
            if key not in data or data[key] is None:
                return default
            val = data[key]
            if not isinstance(val, str):
                raise SparseProbeError(f"{key} must be a string")
            return val

        def _int_field(key: str, *, default: int | None = None, min_value: int = 0) -> int:
            if key not in data:
                if default is None:
                    raise KeyError(key)
                return validate_positive_int(default, key, min_value=min_value)
            return validate_positive_int(data[key], key, min_value=min_value)

        passed_raw = data.get("passed", False)
        if not isinstance(passed_raw, bool):
            raise SparseProbeError(f"passed must be a boolean, got {type(passed_raw).__name__}")

        seed_raw = data["seed"]
        if isinstance(seed_raw, bool) or not isinstance(seed_raw, int):
            raise SparseProbeError(f"seed must be an integer, got {type(seed_raw).__name__}")

        target_tokens = _int_field("target_tokens", min_value=1)
        estimated_tokens = _int_field("estimated_tokens", default=target_tokens, min_value=0)
        ttft_raw = data.get("ttft_seconds")
        bm25_raw = data.get("bm25_recall")

        return cls(
            probe_id=_req_str("probe_id"),
            family=_req_str("family"),
            model=_req_str("model"),
            reasoning_effort=_opt_str("reasoning_effort", "default"),
            target_tokens=target_tokens,
            estimated_tokens=estimated_tokens,
            seed=seed_raw,
            depth_fraction=validate_finite_float(data.get("depth_fraction", 0.5), "depth_fraction"),
            status=_opt_str("status", "ok"),
            passed=passed_raw,
            score=validate_finite_float(
                data.get("score", 0.0), "score", min_value=0.0, max_value=1.0
            ),
            failure_mode=(
                _opt_str("failure_mode", "") if data.get("failure_mode") is not None else None
            ),
            expected=data.get("expected"),
            extracted=data.get("extracted"),
            raw_answer=_opt_str("raw_answer", ""),
            input_tokens=_int_field("input_tokens", default=0, min_value=0),
            cached_tokens=_int_field("cached_tokens", default=0, min_value=0),
            output_tokens=_int_field("output_tokens", default=0, min_value=0),
            reasoning_tokens=_int_field("reasoning_tokens", default=0, min_value=0),
            total_tokens=_int_field("total_tokens", default=0, min_value=0),
            ttft_seconds=(
                validate_finite_float(ttft_raw, "ttft_seconds", min_value=0.0)
                if ttft_raw is not None
                else None
            ),
            total_seconds=validate_finite_float(
                data.get("total_seconds", 0.0), "total_seconds", min_value=0.0
            ),
            bm25_recall=(
                validate_finite_float(bm25_raw, "bm25_recall", min_value=0.0, max_value=1.0)
                if bm25_raw is not None
                else None
            ),
            error_message=(
                _opt_str("error_message", "") if data.get("error_message") is not None else None
            ),
            timestamp_utc=_opt_str("timestamp_utc", ""),
        )
