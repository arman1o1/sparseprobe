"""Command-line interface for sparseprobe."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from sparseprobe.probes import PROBE_FAMILIES, generate_probe, verify_answer
from sparseprobe.report import render_markdown_report, render_svg_heatmap, summarize_records
from sparseprobe.runner import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    RunnerConfig,
    load_completed_records,
    run_suite,
)
from sparseprobe.schema import (
    ProbeSpec,
    SparseProbeError,
    safe_json_dumps,
    validate_finite_float,
    validate_positive_int,
)
from sparseprobe.tokens import DEFAULT_CHARS_PER_TOKEN


def _parse_int_csv(raw: str, name: str) -> list[int]:
    values: list[int] = []
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if not cleaned:
            continue
        mult = 1
        if cleaned.endswith("m"):
            mult = 1_000_000
            cleaned = cleaned[:-1]
        elif cleaned.endswith("k"):
            mult = 1_000
            cleaned = cleaned[:-1]
        try:
            num = float(cleaned)
        except ValueError as exc:
            raise SparseProbeError(f"Invalid {name} token value: {part!r}") from exc
        num = validate_finite_float(num, name)
        if num <= 0.0:
            raise SparseProbeError(f"{name} must be > 0, got {num}")
        val = int(round(num * mult))
        validate_positive_int(val, name, min_value=512)
        values.append(val)
    if not values:
        raise SparseProbeError(f"{name} must contain at least one length")
    return list(dict.fromkeys(values))


def _parse_families(raw: str) -> list[str]:
    if raw.strip().lower() == "all":
        return list(PROBE_FAMILIES)
    fams = [p.strip() for p in raw.split(",") if p.strip()]
    for fam in fams:
        if fam not in PROBE_FAMILIES:
            raise SparseProbeError(f"Unknown family {fam!r}; expected one of {PROBE_FAMILIES}")
    if not fams:
        raise SparseProbeError("At least one probe family must be selected")
    return list(dict.fromkeys(fams))


def build_probes_for_args(
    families: Sequence[str],
    lengths: Sequence[int],
    seeds: int,
    *,
    base_seed: int = 100,
    chars_per_token: float = DEFAULT_CHARS_PER_TOKEN,
) -> list[ProbeSpec]:
    """Build a deterministic grid of ProbeSpecs across families, lengths, and seeds."""
    validate_positive_int(seeds, "seeds", min_value=1)
    depths = [0.15, 0.38, 0.62, 0.85]
    probes: list[ProbeSpec] = []
    for length in lengths:
        for fam in families:
            for s_idx in range(seeds):
                seed = base_seed + s_idx * 17 + (length % 997)
                depth = depths[s_idx % len(depths)]
                probes.append(
                    generate_probe(
                        fam,
                        length,
                        seed,
                        depth_fraction=depth,
                        chars_per_token=chars_per_token,
                    )
                )
    return probes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sparseprobe",
        description="Adversarial sparse-attention vs. retrieval stress-test suite (128K to 4M+ tokens).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # generate
    gen_p = sub.add_parser(
        "generate", help="Generate a deterministic probe manifest (no API calls)."
    )
    gen_p.add_argument("--families", default="all", help="Comma-separated families or 'all'.")
    gen_p.add_argument(
        "--lengths",
        default="128k,512k,1m",
        help="Comma-separated token budgets (e.g. 128k,1m,3.5m).",
    )
    gen_p.add_argument("--seeds", type=int, default=2, help="Probes per (family, length) cell.")
    gen_p.add_argument("--base-seed", type=int, default=100, help="Starting RNG seed.")
    gen_p.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    gen_p.add_argument(
        "-o", "--output", type=Path, default=None, help="Optional JSON manifest output path."
    )

    # run
    run_p = sub.add_parser("run", help="Execute probes against an OpenAI-compatible API.")
    run_p.add_argument("--families", default="all", help="Comma-separated families or 'all'.")
    run_p.add_argument("--lengths", default="128k,512k,1m", help="Comma-separated token budgets.")
    run_p.add_argument("--seeds", type=int, default=2, help="Probes per (family, length) cell.")
    run_p.add_argument("--base-seed", type=int, default=100, help="Starting RNG seed.")
    run_p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    run_p.add_argument("--model", default=DEFAULT_MODEL)
    run_p.add_argument(
        "--api-key", default=None, help="API key (defaults to SUBQ_API_KEY / OPENAI_API_KEY)."
    )
    run_p.add_argument("--api-mode", choices=["responses", "chat"], default="responses")
    run_p.add_argument(
        "--reasoning-effort", default="low", help="Reasoning effort: low, high, max, or none."
    )
    run_p.add_argument("--concurrency", type=int, default=4)
    run_p.add_argument(
        "--tpm-limit",
        type=int,
        default=None,
        help="Optional input tokens-per-minute pacer (e.g. 4600000 for a 5M TPM tier).",
    )
    run_p.add_argument("--timeout", type=float, default=300.0)
    run_p.add_argument("--max-retries", type=int, default=4)
    run_p.add_argument("--no-stream", action="store_true")
    run_p.add_argument("--no-bm25", action="store_true")
    run_p.add_argument("--no-resume", action="store_true")
    run_p.add_argument("--chars-per-token", type=float, default=DEFAULT_CHARS_PER_TOKEN)
    run_p.add_argument(
        "-o",
        "--output",
        type=Path,
        required=True,
        help="JSONL output path for checkpointed results.",
    )

    # report
    rep_p = sub.add_parser(
        "report", help="Aggregate JSONL run records into Markdown, JSON, and SVG heatmap."
    )
    rep_p.add_argument("input_jsonl", type=Path, help="Path to JSONL results file.")
    rep_p.add_argument("--markdown", type=Path, default=None, help="Output Markdown report path.")
    rep_p.add_argument("--summary-json", type=Path, default=None, help="Output summary JSON path.")
    rep_p.add_argument("--svg", type=Path, default=None, help="Output SVG heatmap path.")
    rep_p.add_argument("--title", default="SparseProbe Benchmark Report")

    # verify
    ver_p = sub.add_parser(
        "verify", help="Verify a single candidate answer against a regenerated probe."
    )
    ver_p.add_argument("--family", choices=list(PROBE_FAMILIES), required=True)
    ver_p.add_argument("--length", required=True, help="Target token length (e.g. 128k).")
    ver_p.add_argument("--seed", type=int, required=True)
    ver_p.add_argument("--depth", type=float, default=0.5)
    ver_p.add_argument("--answer", required=True, help="Raw model response string to verify.")

    return parser


def _reconfigure_utf8_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: Sequence[str] | None = None) -> int:
    _reconfigure_utf8_streams()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)

        if args.command == "generate":
            families = _parse_families(args.families)
            lengths = _parse_int_csv(args.lengths, "lengths")
            probes = build_probes_for_args(
                families,
                lengths,
                args.seeds,
                base_seed=args.base_seed,
                chars_per_token=args.chars_per_token,
            )
            manifest = {
                "probe_count": len(probes),
                "total_estimated_tokens": sum(p.estimated_tokens for p in probes),
                "probes": [p.to_manifest_dict() for p in probes],
            }
            payload = safe_json_dumps(manifest, indent=2)
            if args.output is not None:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(payload + "\n", encoding="utf-8", newline="\n")
            else:
                sys.stdout.write(payload + "\n")
            return 0

        if args.command == "run":
            families = _parse_families(args.families)
            lengths = _parse_int_csv(args.lengths, "lengths")
            probes = build_probes_for_args(
                families,
                lengths,
                args.seeds,
                base_seed=args.base_seed,
                chars_per_token=args.chars_per_token,
            )
            config = RunnerConfig(
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key,
                api_mode=args.api_mode,
                reasoning_effort=args.reasoning_effort,
                concurrency=args.concurrency,
                tpm_limit=args.tpm_limit,
                timeout_seconds=args.timeout,
                max_retries=args.max_retries,
                stream=not args.no_stream,
                compute_bm25=not args.no_bm25,
            )

            def _progress(rec) -> None:
                status_tag = "PASS" if rec.passed else ("ERR" if rec.status != "ok" else "FAIL")
                sys.stderr.write(
                    f"[{status_tag}] {rec.probe_id} effort={rec.reasoning_effort} "
                    f"in={rec.input_tokens:,} ttft={rec.ttft_seconds}s score={rec.score}\n"
                )

            records = asyncio.run(
                run_suite(
                    probes,
                    config,
                    output_jsonl=args.output,
                    resume=not args.no_resume,
                    on_record=_progress,
                )
            )
            summary = summarize_records(records)
            sys.stdout.write(safe_json_dumps(summary["tokens"], indent=2) + "\n")
            return 1 if summary["error_runs"] > 0 else 0

        if args.command == "report":
            if not args.input_jsonl.is_file():
                raise SparseProbeError(f"Results JSONL file not found: {args.input_jsonl}")
            records = load_completed_records(args.input_jsonl)
            summary = summarize_records(records)
            md = render_markdown_report(summary, title=args.title)
            if args.markdown is not None:
                args.markdown.parent.mkdir(parents=True, exist_ok=True)
                args.markdown.write_text(md, encoding="utf-8", newline="\n")
            else:
                sys.stdout.write(md)
            if args.summary_json is not None:
                args.summary_json.parent.mkdir(parents=True, exist_ok=True)
                args.summary_json.write_text(
                    safe_json_dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
                )
            if args.svg is not None:
                args.svg.parent.mkdir(parents=True, exist_ok=True)
                args.svg.write_text(
                    render_svg_heatmap(summary, title=args.title),
                    encoding="utf-8",
                    newline="\n",
                )
            return 0

        if args.command == "verify":
            if "," in args.length:
                raise SparseProbeError(f"length must be a single value, got {args.length!r}")
            length = _parse_int_csv(args.length, "length")[0]
            probe = generate_probe(args.family, length, args.seed, depth_fraction=args.depth)
            verdict = verify_answer(probe, args.answer)
            sys.stdout.write(safe_json_dumps(verdict.to_dict(), indent=2) + "\n")
            return 0 if verdict.passed else 1

        return 2
    except BrokenPipeError:
        return 0
    except SparseProbeError as exc:
        sys.stderr.write(f"sparseprobe error: {exc}\n")
        return 2
    except (OSError, ValueError) as exc:
        sys.stderr.write(f"sparseprobe I/O error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
