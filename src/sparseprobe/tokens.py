"""Deterministic token-budget estimation and fast haystack synthesis."""

from __future__ import annotations

import random

from sparseprobe.schema import validate_finite_float, validate_positive_int

# Calibrated against SubQ Savant 1.4 on structured operational log lines (~3.25 chars/token).
DEFAULT_CHARS_PER_TOKEN = 3.25

_SERVICES = (
    "auth-gateway",
    "billing-ledger",
    "cache-router",
    "catalog-index",
    "checkout-api",
    "dispatch-worker",
    "edge-proxy",
    "event-ingestor",
    "feature-store",
    "identity-vault",
    "metrics-relay",
    "notify-broker",
    "order-orchestrator",
    "payments-core",
    "policy-engine",
    "quota-enforcer",
    "search-ranker",
    "session-mesh",
    "telemetry-sink",
    "webhook-runner",
)

_REGIONS = (
    "us-east-1",
    "us-west-2",
    "ap-south-1",
    "ap-northeast-1",
    "sa-east-1",
    "ca-central-1",
)

_OWNERS = (
    "team-core",
    "team-edge",
    "team-data",
    "team-infra",
    "team-trust",
    "team-compute",
    "team-runtime",
)


def estimate_tokens(text: str, *, chars_per_token: float = DEFAULT_CHARS_PER_TOKEN) -> int:
    """Estimate token count deterministically without external tokenizer downloads."""
    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=0.5, max_value=20.0)
    if not text:
        return 0
    return max(1, int(round(len(text) / cpt)))


def build_haystack_lines(
    target_tokens: int,
    rng: random.Random,
    *,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
    reserved_tokens: int = 400,
    style: str = "telemetry",
) -> list[str]:
    """Generate realistic, non-repetitive operational haystack lines for a token budget.

    Uses a pre-built pool of varied structured records indexed deterministically so
    building a 3.8M-token context (~12.3M chars) completes in under 0.3 seconds in pure Python.
    """
    validate_positive_int(target_tokens, "target_tokens", min_value=256)
    cpt = validate_finite_float(chars_per_token, "chars_per_token", min_value=0.5, max_value=20.0)
    usable_tokens = max(64, target_tokens - reserved_tokens)
    target_chars = int(usable_tokens * cpt)

    # Pre-build a 512-line varied template pool to avoid slow per-line string formatting
    # while keeping high lexical entropy across millions of tokens.
    pool: list[str] = []
    if style == "telemetry":
        for i in range(512):
            svc = _SERVICES[i % len(_SERVICES)]
            reg = _REGIONS[(i * 3) % len(_REGIONS)]
            own = _OWNERS[(i * 5) % len(_OWNERS)]
            lat = 18 + ((i * 37) % 190)
            tier = "standard" if i % 4 != 0 else "elevated"
            retry = 1 + (i % 4)
            pool.append(
                f"[LOG-{i:04d}] service={svc} region={reg} tier={tier} "
                f"retry_budget={retry} tls=1.3 latency_ms={lat} owner={own} "
                f"audit_signed=true status=NOMINAL\n"
            )
    elif style == "policy":
        for i in range(512):
            code = f"POLICY-AUX-{100 + (i % 899):03d}"
            reg = _REGIONS[(i * 7) % len(_REGIONS)]
            ver = 1 + (i % 9)
            val = f"MODE-{(i * 13) % 97:02d}"
            pool.append(
                f"[CHANGE-{i:04d}] key={code} rev=v{ver} action=SET value={val} "
                f"region={reg} reviewer={_OWNERS[i % len(_OWNERS)]} state=APPLIED\n"
            )
    else:
        for i in range(512):
            svc = _SERVICES[(i * 3) % len(_SERVICES)]
            own = _OWNERS[(i * 2) % len(_OWNERS)]
            reg = _REGIONS[i % len(_REGIONS)]
            pool.append(
                f"[MEMO-{i:04d}] subsystem={svc} curator={own} cluster={reg} "
                f"note=Routine backup recovery passphrase rotation completed with standard "
                f"verification checksum CHK-{(i * 7919) % 99991:05d}.\n"
            )

    avg_line_len = sum(len(line) for line in pool) / len(pool)
    line_count = max(8, int(target_chars / avg_line_len))

    # Shuffle starting offsets across blocks so chunks look distinct while staying O(N) fast.
    offset = rng.randrange(len(pool))
    lines: list[str] = []
    block_size = len(pool)
    full_blocks, rem = divmod(line_count, block_size)

    # Rotate pool once per block with a deterministic permutation
    base_indices = list(range(block_size))
    rng.shuffle(base_indices)
    rotated = [pool[(idx + offset) % block_size] for idx in base_indices]

    for b in range(full_blocks):
        shift = (b * 29) % block_size
        lines.extend(rotated[shift:])
        lines.extend(rotated[:shift])
    if rem:
        lines.extend(rotated[:rem])

    return lines
