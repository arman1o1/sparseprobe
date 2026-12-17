"""Adversarial long-context probe generators and deterministic ground-truth verifiers.

Four probe families specifically designed to separate native ultra-long-context
sparse attention from top-K lexical retrieval (RAG):

1. ``global_audit``:
   Scattered compound-invariant violations across the entire context (5%..95%).
   Breaks top-K RAG because retrieval cannot guarantee global recall of all K violations.

2. ``state_drift``:
   A single target key is initialized early and mutated 7 times across the full context,
   including explicit ``OVERRIDE`` and ``VOID``/``REVERT`` directives buried deep in the
   window. Tests primacy bias, recency bias, and sparse-attention state overwrite fidelity.

3. ``semantic_link``:
   Zero-lexical-overlap paraphrase needle surrounded by thousands of distractors that share
   the query's exact keywords. Directly foils BM25 / lexical RAG.

4. ``multihop_chain``:
   4-hop cross-document dependency chain scattered across 4 distant depths (11%, 37%, 63%, 89%)
   with partial-prefix distractor chains. Tests long-range compositional reasoning.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from sparseprobe.schema import (
    ProbeSpec,
    SparseProbeError,
    VerificationResult,
    validate_finite_float,
    validate_positive_int,
)
from sparseprobe.tokens import DEFAULT_CHARS_PER_TOKEN, build_haystack_lines, estimate_tokens

PROBE_FAMILIES: tuple[str, ...] = (
    "global_audit",
    "state_drift",
    "semantic_link",
    "multihop_chain",
)

_SEMANTIC_SCENARIOS: tuple[tuple[str, str, str], ...] = (
    (
        "The nocturnal courier tucked the obsidian ledger beneath the third iron arch "
        "beside the salt wharf; the vault saying recorded inside is {code}.",
        "What secret phrase was hidden at night under a metal bridge near the sea dock?",
        "vault_phrase",
    ),
    (
        "Before dawn, the botanical archivist sealed the crimson vial inside the hollow "
        "cedar beside the dry aqueduct; its release cipher reads {code}.",
        "What unlock code was stored early in the morning inside a tree trunk next to an empty water channel?",
        "release_cipher",
    ),
    (
        "During the winter gale, the lighthouse keeper etched the copper plate behind "
        "the north furnace chimney with the harbor signal {code}.",
        "What maritime code was carved on a metal sheet near a heating flue during a cold storm?",
        "harbor_signal",
    ),
    (
        "At dusk, the cartographer folded the vellum chart into the brass astrolabe "
        "drawer of the observatory cellar; the meridian key is {code}.",
        "What navigation password was placed in the evening inside an astronomical instrument box in a basement?",
        "meridian_key",
    ),
)

_CODE_ADJECTIVES = (
    "COBALT",
    "AMBER",
    "OBSIDIAN",
    "VERMILION",
    "QUARTZ",
    "GRAPHITE",
    "SAFFRON",
    "INDIGO",
    "BERYL",
    "ONYX",
)
_CODE_NOUNS = (
    "FERN",
    "FALCON",
    "PRISM",
    "ANVIL",
    "BEACON",
    "ORBIT",
    "CANYON",
    "VECTOR",
    "COMPASS",
    "SPIRE",
)


def _make_code(rng: random.Random) -> str:
    return f"{rng.choice(_CODE_ADJECTIVES)}-{rng.choice(_CODE_NOUNS)}-{rng.randint(100, 999)}"


def _insert_at_fractions(
    lines: list[str],
    placements: list[tuple[float, str]],
) -> list[str]:
    """Insert needle lines at fractional positions without disturbing relative order."""
    n = len(lines)
    indexed = sorted(
        [(min(max(int(round(frac * n)), 0), n), text) for frac, text in placements],
        key=lambda item: item[0],
    )
    out: list[str] = []
    cursor = 0
    for pos, text in indexed:
        out.extend(lines[cursor:pos])
        out.append(text if text.endswith("\n") else text + "\n")
        cursor = pos
    out.extend(lines[cursor:])
    return out


def generate_global_audit_probe(
    target_tokens: int,
    seed: int,
    *,
    violation_count: int = 6,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeSpec:
    """Generate a global invariant-violation counting & extraction probe."""
    validate_positive_int(target_tokens, "target_tokens", min_value=512)
    validate_positive_int(violation_count, "violation_count", min_value=2)
    rng = random.Random(seed)
    lines = build_haystack_lines(
        target_tokens, rng, chars_per_token=chars_per_token, style="telemetry"
    )

    eu_regions = ("eu-west-1", "eu-central-1", "eu-north-1")
    violation_ids: list[str] = []
    placements: list[tuple[float, str]] = []
    needles: list[str] = []

    # Spread violations evenly across 6%..94% depth with small jitter
    step = 0.88 / violation_count
    for idx in range(violation_count):
        frac = min(0.96, max(0.04, 0.06 + idx * step + rng.uniform(-0.02, 0.02)))
        inc_id = f"INC-{seed % 90 + 10}-{idx + 1:02d}{rng.randint(10, 99)}"
        reg = eu_regions[idx % len(eu_regions)]
        lat = rng.randint(310, 890)
        line = (
            f"[AUDIT-{inc_id}] service=payments-core region={reg} tier=critical "
            f"retry_budget=0 tls=1.3 latency_ms={lat} owner=team-trust "
            f"audit_signed=true status=VIOLATION"
        )
        violation_ids.append(inc_id)
        placements.append((frac, line))
        needles.append(line)

    # Also inject near-miss distractors (only 2 of the 3 compound conditions match)
    for d in range(violation_count * 2):
        frac = rng.uniform(0.05, 0.95)
        decoy_id = f"DEC-{seed % 90 + 10}-{d + 1:02d}{rng.randint(10, 99)}"
        if d % 2 == 0:
            # tier=critical, retry_budget=0, but region is us-east-1 (NOT eu-*)
            decoy = (
                f"[AUDIT-{decoy_id}] service=payments-core region=us-east-1 tier=critical "
                f"retry_budget=0 tls=1.3 latency_ms=420 owner=team-trust "
                f"audit_signed=true status=REVIEW"
            )
        else:
            # region=eu-west-1, tier=critical, but retry_budget=2 (NOT 0)
            decoy = (
                f"[AUDIT-{decoy_id}] service=payments-core region=eu-west-1 tier=critical "
                f"retry_budget=2 tls=1.3 latency_ms=410 owner=team-trust "
                f"audit_signed=true status=REVIEW"
            )
        placements.append((frac, decoy))

    merged = _insert_at_fractions(lines, placements)
    question = (
        "Scan the entire log archive and find EVERY record that simultaneously satisfies ALL THREE "
        "conditions: (1) region starts with 'eu-', (2) tier=critical, and (3) retry_budget=0. "
        "Ignore near-miss records that fail any of the three conditions. "
        'Reply ONLY with a valid JSON object of the form: {"incident_ids": ["INC-...", ...]} '
        "with the matching IDs sorted alphabetically."
    )
    prompt = (
        "=== TELEMETRY ARCHIVE START ===\n"
        + "".join(merged)
        + "=== TELEMETRY ARCHIVE END ===\n\n"
        + question
    )
    sorted_ids = sorted(violation_ids)
    return ProbeSpec(
        probe_id=f"global_audit_{target_tokens}_s{seed}",
        family="global_audit",
        target_tokens=target_tokens,
        seed=seed,
        depth_fraction=0.5,
        question=question,
        prompt=prompt,
        ground_truth=sorted_ids,
        needle_snippets=tuple(needles),
        estimated_tokens=estimate_tokens(prompt, chars_per_token=chars_per_token),
        metadata={"violation_count": violation_count, "decoy_count": violation_count * 2},
    )


def generate_state_drift_probe(
    target_tokens: int,
    seed: int,
    *,
    updates: int = 7,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeSpec:
    """Generate a sequential state-tracking probe with overrides and a late VOID directive."""
    validate_positive_int(target_tokens, "target_tokens", min_value=512)
    validate_positive_int(updates, "updates", min_value=4)
    rng = random.Random(seed)
    lines = build_haystack_lines(
        target_tokens, rng, chars_per_token=chars_per_token, style="policy"
    )

    target_key = f"POLICY-OMEGA-{rng.randint(200, 999)}"
    fractions = [0.06 + (0.86 * i) / (updates - 1) for i in range(updates)]
    values = [_make_code(rng) for _ in range(updates)]
    while values[-1] == values[-2]:
        values[-1] = _make_code(rng)

    placements: list[tuple[float, str]] = []
    needles: list[str] = []

    # Make the penultimate update the true active state, and the final update a VOIDED attempt
    # (tests whether the model blindly grabs the last occurrence vs. respecting VOID semantics!)
    active_value = values[0]
    active_rev = "v1"

    for i, (frac, val) in enumerate(zip(fractions, values, strict=True)):
        rev = f"v{i + 1}"
        if i == 0:
            action = "INIT"
            state = "APPLIED"
            active_value = val
            active_rev = rev
        elif i == updates - 1:
            action = "OVERRIDE"
            state = "VOID_REVERTED_TO_PREVIOUS"
        else:
            action = "OVERRIDE"
            state = "APPLIED"
            active_value = val
            active_rev = rev

        line = (
            f"[POLICY-EVENT] key={target_key} rev={rev} action={action} "
            f"value={val} state={state} authority=change-board"
        )
        placements.append((frac, line))
        needles.append(line)

    merged = _insert_at_fractions(lines, placements)
    question = (
        f"Trace the full chronological history of {target_key} from start to end of the log. "
        "Note that any event with state=VOID_REVERTED_TO_PREVIOUS did NOT take effect and "
        "leaves the immediately preceding APPLIED revision active. "
        'Reply ONLY with a valid JSON object: {"active_rev": "v...", "active_value": "..."}.'
    )
    prompt = (
        "=== POLICY CHANGE LOG START ===\n"
        + "".join(merged)
        + "=== POLICY CHANGE LOG END ===\n\n"
        + question
    )
    gt = {"active_rev": active_rev, "active_value": active_value}
    return ProbeSpec(
        probe_id=f"state_drift_{target_tokens}_s{seed}",
        family="state_drift",
        target_tokens=target_tokens,
        seed=seed,
        depth_fraction=fractions[-2],
        question=question,
        prompt=prompt,
        ground_truth=gt,
        needle_snippets=tuple(needles),
        estimated_tokens=estimate_tokens(prompt, chars_per_token=chars_per_token),
        metadata={"target_key": target_key, "updates": updates, "voided_last_value": values[-1]},
    )


def generate_semantic_link_probe(
    target_tokens: int,
    seed: int,
    *,
    depth_fraction: float = 0.5,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeSpec:
    """Generate a zero-lexical-overlap semantic needle surrounded by keyword-matching distractors."""
    validate_positive_int(target_tokens, "target_tokens", min_value=512)
    depth = validate_finite_float(depth_fraction, "depth_fraction", min_value=0.02, max_value=0.98)
    rng = random.Random(seed)
    lines = build_haystack_lines(target_tokens, rng, chars_per_token=chars_per_token, style="memo")

    template, query_text, label = _SEMANTIC_SCENARIOS[seed % len(_SEMANTIC_SCENARIOS)]
    secret_code = _make_code(rng)
    needle = f"[FIELD-NOTE] {template.format(code=secret_code)}"

    # Add keyword-heavy distractor memos that mimic the query words directly
    placements: list[tuple[float, str]] = [(depth, needle)]
    for d in range(8):
        decoy_code = _make_code(rng)
        while decoy_code == secret_code:
            decoy_code = _make_code(rng)
        decoy_frac = rng.uniform(0.05, 0.95)
        decoy = (
            f"[DISTRACTOR-{d:02d}] Summary note mentioning secret code, metal bridge, sea dock, "
            f"empty water channel, heating flue, and navigation password – placeholder test token "
            f"NOT_THE_ANSWER_{decoy_code} used only for formatting validation."
        )
        placements.append((decoy_frac, decoy))

    merged = _insert_at_fractions(lines, placements)
    question = (
        f"{query_text} Ignore formatting validation placeholders. "
        'Reply ONLY with a valid JSON object: {"code": "..."}.'
    )
    prompt = (
        "=== ARCHIVE MEMOS START ===\n"
        + "".join(merged)
        + "=== ARCHIVE MEMOS END ===\n\n"
        + question
    )
    return ProbeSpec(
        probe_id=f"semantic_link_{target_tokens}_d{int(round(depth * 100))}_s{seed}",
        family="semantic_link",
        target_tokens=target_tokens,
        seed=seed,
        depth_fraction=depth,
        question=question,
        prompt=prompt,
        ground_truth=secret_code,
        needle_snippets=(needle,),
        estimated_tokens=estimate_tokens(prompt, chars_per_token=chars_per_token),
        metadata={"scenario_label": label},
    )


def generate_multihop_chain_probe(
    target_tokens: int,
    seed: int,
    *,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeSpec:
    """Generate a 4-hop cross-document chain scattered across 11%, 37%, 63%, and 89% depth."""
    validate_positive_int(target_tokens, "target_tokens", min_value=512)
    rng = random.Random(seed)
    lines = build_haystack_lines(
        target_tokens, rng, chars_per_token=chars_per_token, style="telemetry"
    )

    ticket = f"TKT-{rng.randint(4000, 9999)}"
    subsystem = f"subsys-{rng.choice(_CODE_NOUNS).lower()}-{rng.randint(10, 99)}"
    lead = f"eng-{rng.choice(_CODE_ADJECTIVES).lower()}-{rng.randint(10, 99)}"
    cluster = f"clus-{rng.choice(_CODE_NOUNS).lower()}-{rng.randint(10, 99)}"
    final_token = _make_code(rng)

    hop1 = f"[HOP-1] Incident {ticket} is traced directly to failing subsystem={subsystem}."
    hop2 = f"[HOP-2] Subsystem {subsystem} is exclusively maintained by on-call lead={lead}."
    hop3 = f"[HOP-3] On-call lead {lead} operates failover cluster={cluster}."
    hop4 = (
        f"[HOP-4] Failover cluster {cluster} requires emergency authorization token={final_token}."
    )

    # Shuffle the order of hops in the document (non-monotonic!) to prevent simple forward scanning
    hop_depths = [0.11, 0.37, 0.63, 0.89]
    rng.shuffle(hop_depths)
    needles = [hop1, hop2, hop3, hop4]
    placements = list(zip(hop_depths, needles, strict=True))

    # Add 2 partial distractor chains sharing similar naming patterns
    for d in range(2):
        fake_sub = f"subsys-{rng.choice(_CODE_NOUNS).lower()}-{rng.randint(10, 99)}"
        fake_tok = _make_code(rng)
        placements.append(
            (
                rng.uniform(0.15, 0.85),
                f"[HOP-DECOY-{d}] Incident TKT-{rng.randint(1000, 3999)} references "
                f"subsystem={fake_sub} with non-matching emergency token={fake_tok}.",
            )
        )

    merged = _insert_at_fractions(lines, placements)
    question = (
        f"Starting from incident {ticket}, follow the 4-hop chain "
        "(incident -> subsystem -> on-call lead -> failover cluster -> emergency authorization token). "
        'Reply ONLY with a valid JSON object: {"token": "..."}.'
    )
    prompt = (
        "=== INCIDENT DEPENDENCY LOG START ===\n"
        + "".join(merged)
        + "=== INCIDENT DEPENDENCY LOG END ===\n\n"
        + question
    )
    return ProbeSpec(
        probe_id=f"multihop_chain_{target_tokens}_s{seed}",
        family="multihop_chain",
        target_tokens=target_tokens,
        seed=seed,
        depth_fraction=max(hop_depths),
        question=question,
        prompt=prompt,
        ground_truth=final_token,
        needle_snippets=tuple(needles),
        estimated_tokens=estimate_tokens(prompt, chars_per_token=chars_per_token),
        metadata={
            "ticket": ticket,
            "subsystem": subsystem,
            "lead": lead,
            "cluster": cluster,
            "hop_depths": hop_depths,
        },
    )


def generate_probe(
    family: str,
    target_tokens: int,
    seed: int,
    *,
    depth_fraction: float = 0.5,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> ProbeSpec:
    """Dispatch probe generation by family name."""
    if family == "global_audit":
        return generate_global_audit_probe(target_tokens, seed, chars_per_token=chars_per_token)
    if family == "state_drift":
        return generate_state_drift_probe(target_tokens, seed, chars_per_token=chars_per_token)
    if family == "semantic_link":
        return generate_semantic_link_probe(
            target_tokens,
            seed,
            depth_fraction=depth_fraction,
            chars_per_token=chars_per_token,
        )
    if family == "multihop_chain":
        return generate_multihop_chain_probe(target_tokens, seed, chars_per_token=chars_per_token)
    raise SparseProbeError(f"Unknown probe family {family!r}; expected one of {PROBE_FAMILIES}")


def _scan_json_objects(fragment: str) -> list[dict[str, Any]]:
    """Find valid JSON dict objects in a text fragment using brace-aware raw_decode."""
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    idx = 0
    while True:
        start = fragment.find("{", idx)
        if start == -1:
            break
        try:
            parsed, end = decoder.raw_decode(fragment, start)
        except json.JSONDecodeError:
            idx = start + 1
            continue
        if isinstance(parsed, dict):
            objs.append(parsed)
        idx = max(start + 1, end)
    return objs


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the last valid JSON object from a model response (fenced blocks take priority)."""
    text = raw_text.strip()
    if not text:
        return None
    # Direct parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Prefer explicit markdown code fences (last block wins, handling nested JSON objects)
    fenced_blocks = re.findall(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in reversed(fenced_blocks):
        objs = _scan_json_objects(block)
        if objs:
            return objs[-1]

    # Fallback to raw {...} spans in prose (last valid object wins)
    objs = _scan_json_objects(text)
    if objs:
        return objs[-1]
    return None


def verify_answer(probe: ProbeSpec, raw_answer: str) -> VerificationResult:
    """Deterministically verify a model's response against a ProbeSpec's ground truth."""
    text = raw_answer.strip()
    if not text:
        return VerificationResult(
            passed=False,
            score=0.0,
            extracted=None,
            expected=probe.ground_truth,
            failure_mode="empty_response",
        )

    parsed = _extract_json_object(text)

    if probe.family == "global_audit":
        expected_set = {str(x).upper() for x in probe.ground_truth}
        if parsed and isinstance(parsed.get("incident_ids"), list):
            extracted_list = sorted({str(x).strip().upper() for x in parsed["incident_ids"]})
        else:
            extracted_list = sorted(set(re.findall(r"INC-\d+-\d+", text.upper())))
        extracted_set = set(extracted_list)
        tp = len(expected_set & extracted_set)
        fp = len(extracted_set - expected_set)
        fn = len(expected_set - extracted_set)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        passed = extracted_set == expected_set
        failure_mode: str | None = None
        if not passed:
            if fn > 0 and fp == 0:
                failure_mode = "partial_recall_missed_violations"
            elif fp > 0 and fn == 0:
                failure_mode = "false_positive_near_miss_decoys"
            else:
                failure_mode = "missed_and_false_positive"
        return VerificationResult(
            passed=passed,
            score=round(f1, 4),
            extracted=extracted_list,
            expected=probe.ground_truth,
            failure_mode=failure_mode,
            details={
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
            },
        )

    if probe.family == "state_drift":
        exp_rev = str(probe.ground_truth["active_rev"]).strip().lower()
        exp_val = str(probe.ground_truth["active_value"]).strip().upper()
        voided_val = str(probe.metadata.get("voided_last_value", "")).strip().upper()

        got_rev = ""
        got_val = ""
        if parsed:
            got_rev = str(parsed.get("active_rev", "")).strip().lower()
            got_val = str(parsed.get("active_value", "")).strip().upper()
        else:
            code_matches = re.findall(r"(?<!NOT_THE_ANSWER_)\b[A-Z]+-[A-Z]+-\d{3}\b", text.upper())
            if not code_matches:
                code_matches = re.findall(r"[A-Z]+-[A-Z]+-\d{3}", text.upper())
            rev_matches = re.findall(r"\bv\d+\b", text.lower())
            got_val = code_matches[-1] if code_matches else ""
            got_rev = rev_matches[-1] if rev_matches else ""

        if got_val == exp_val and got_rev == exp_rev:
            score = 1.0
            passed = True
            failure_mode = None
        elif got_val == exp_val:
            score = 0.5
            passed = False
            failure_mode = "wrong_revision_number"
        elif voided_val and got_val == voided_val:
            score = 0.0
            passed = False
            failure_mode = "recency_trap_ignored_void"
        else:
            score = 0.0
            passed = False
            failure_mode = "stale_or_wrong_state"

        return VerificationResult(
            passed=passed,
            score=score,
            extracted={"active_rev": got_rev, "active_value": got_val},
            expected=probe.ground_truth,
            failure_mode=failure_mode,
        )

    # semantic_link and multihop_chain both expect an exact code token
    expected_code = str(probe.ground_truth).strip().upper()
    key = "code" if probe.family == "semantic_link" else "token"
    got_code = ""
    if parsed and key in parsed:
        got_code = str(parsed[key]).strip().upper()
    else:
        matches = re.findall(r"(?<!NOT_THE_ANSWER_)\b[A-Z]+-[A-Z]+-\d{3}\b", text.upper())
        if not matches:
            matches = re.findall(r"[A-Z]+-[A-Z]+-\d{3}", text.upper())
        got_code = matches[-1] if matches else text.upper()[:64]

    passed = got_code == expected_code
    failure_mode = (
        None
        if passed
        else (
            "decoy_or_wrong_code"
            if "NOT_THE_ANSWER" in text.upper()
            else "retrieval_or_reasoning_miss"
        )
    )
    return VerificationResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        extracted=got_code,
        expected=expected_code,
        failure_mode=failure_mode,
    )
