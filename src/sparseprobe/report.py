"""Scorecard aggregation, Markdown report generation, and standalone SVG heatmap rendering."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from html import escape
from statistics import median
from typing import Any

from sparseprobe.probes import PROBE_FAMILIES
from sparseprobe.schema import ProbeRunRecord

_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _xml_escape(text: str) -> str:
    return escape(_XML_ILLEGAL_RE.sub("", text), quote=True)


def _md_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def _fmt_sec(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}s"


def _fmt_tokens(count: int) -> str:
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    if count >= 1_000:
        return f"{count / 1_000:.0f}K"
    return str(count)


def summarize_records(records: Sequence[ProbeRunRecord]) -> dict[str, Any]:
    """Aggregate raw ProbeRunRecord rows into a structured benchmark summary."""
    ok_records = [r for r in records if r.status == "ok"]
    err_records = [r for r in records if r.status != "ok"]

    total_input = sum(r.input_tokens for r in ok_records)
    total_cached = sum(r.cached_tokens for r in ok_records)
    total_output = sum(r.output_tokens for r in ok_records)
    total_reasoning = sum(r.reasoning_tokens for r in ok_records)
    total_tokens = sum(r.total_tokens for r in ok_records)

    overall_pass_rate = (
        round(sum(1 for r in ok_records if r.passed) / len(ok_records), 4) if ok_records else None
    )
    overall_mean_score = (
        round(sum(r.score for r in ok_records) / len(ok_records), 4) if ok_records else None
    )
    bm25_vals = [r.bm25_recall for r in ok_records if r.bm25_recall is not None]
    overall_bm25_recall = round(sum(bm25_vals) / len(bm25_vals), 4) if bm25_vals else None

    # Group by (target_tokens, family)
    lengths = sorted({r.target_tokens for r in ok_records})
    families = [f for f in PROBE_FAMILIES if any(r.family == f for r in ok_records)]
    for r in ok_records:
        if r.family not in families:
            families.append(r.family)

    by_length: dict[str, dict[str, Any]] = {}
    for length in lengths:
        subset = [r for r in ok_records if r.target_tokens == length]
        ttfts = [r.ttft_seconds for r in subset if r.ttft_seconds is not None]
        totals = [r.total_seconds for r in subset]
        bm25s = [r.bm25_recall for r in subset if r.bm25_recall is not None]
        by_length[str(length)] = {
            "count": len(subset),
            "pass_rate": round(sum(1 for r in subset if r.passed) / len(subset), 4),
            "mean_score": round(sum(r.score for r in subset) / len(subset), 4),
            "bm25_recall": round(sum(bm25s) / len(bm25s), 4) if bm25s else None,
            "median_ttft_s": round(median(ttfts), 3) if ttfts else None,
            "median_total_s": round(median(totals), 3) if totals else None,
            "input_tokens": sum(r.input_tokens for r in subset),
        }

    by_family: dict[str, dict[str, Any]] = {}
    for fam in families:
        subset = [r for r in ok_records if r.family == fam]
        bm25s = [r.bm25_recall for r in subset if r.bm25_recall is not None]
        by_family[fam] = {
            "count": len(subset),
            "pass_rate": round(sum(1 for r in subset if r.passed) / len(subset), 4),
            "mean_score": round(sum(r.score for r in subset) / len(subset), 4),
            "bm25_recall": round(sum(bm25s) / len(bm25s), 4) if bm25s else None,
        }

    matrix: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for fam in families:
        for length in lengths:
            cell = [r for r in ok_records if r.family == fam and r.target_tokens == length]
            if not cell:
                continue
            matrix[fam][str(length)] = {
                "count": len(cell),
                "pass_rate": round(sum(1 for r in cell if r.passed) / len(cell), 4),
                "mean_score": round(sum(r.score for r in cell) / len(cell), 4),
            }

    by_effort: dict[str, dict[str, Any]] = {}
    efforts = sorted({r.reasoning_effort for r in ok_records})
    for eff in efforts:
        subset = [r for r in ok_records if r.reasoning_effort == eff]
        ttfts = [r.ttft_seconds for r in subset if r.ttft_seconds is not None]
        by_effort[eff] = {
            "count": len(subset),
            "pass_rate": round(sum(1 for r in subset if r.passed) / len(subset), 4),
            "mean_score": round(sum(r.score for r in subset) / len(subset), 4),
            "avg_reasoning_tokens": round(sum(r.reasoning_tokens for r in subset) / len(subset), 1),
            "median_ttft_s": round(median(ttfts), 3) if ttfts else None,
        }

    failures = Counter(r.failure_mode for r in ok_records if not r.passed and r.failure_mode)

    models = sorted({r.model for r in records})
    return {
        "models": models,
        "total_runs": len(records),
        "completed_runs": len(ok_records),
        "error_runs": len(err_records),
        "tokens": {
            "input_tokens": total_input,
            "cached_tokens": total_cached,
            "output_tokens": total_output,
            "reasoning_tokens": total_reasoning,
            "total_tokens": total_tokens,
        },
        "overall": {
            "pass_rate": overall_pass_rate,
            "mean_score": overall_mean_score,
            "bm25_recall": overall_bm25_recall,
        },
        "context_lengths": lengths,
        "families": families,
        "by_length": by_length,
        "by_family": by_family,
        "matrix": dict(matrix),
        "by_effort": by_effort,
        "failure_modes": dict(failures.most_common()),
    }


def render_markdown_report(
    summary: dict[str, Any], *, title: str = "SparseProbe Benchmark Report"
) -> str:
    """Render a clean, self-contained Markdown report from a summary dict."""
    models = ", ".join(summary.get("models") or ["unknown"])
    tok = summary["tokens"]
    overall = summary["overall"]
    lengths: list[int] = summary["context_lengths"]
    families: list[str] = summary["families"]

    lines = [
        f"# {title}",
        "",
        f"- **Model(s):** `{_md_cell(models)}`",
        f"- **Completed Probes:** {summary['completed_runs']} / {summary['total_runs']} (errors: {summary['error_runs']})",
        f"- **Total Tokens Processed:** **{tok['total_tokens']:,}** ({_fmt_tokens(tok['total_tokens'])}) – input: {tok['input_tokens']:,}, output: {tok['output_tokens']:,}, reasoning: {tok['reasoning_tokens']:,}",
        f"- **Overall Exact Pass Rate:** **{_fmt_pct(overall['pass_rate'])}** (mean score: {_fmt_pct(overall['mean_score'])})",
        f"- **BM25 Top-K Baseline Needle Recall:** {_fmt_pct(overall['bm25_recall'])}",
        "",
    ]

    if not lengths or not families:
        lines.append("_No completed runs available to tabulate._")
        return "\n".join(lines) + "\n"

    # 1. Context Length x Probe Family Matrix
    lines.append("## Accuracy Matrix (Context Length × Probe Family)")
    lines.append("")
    header = (
        "| Probe Family | "
        + " | ".join(_fmt_tokens(n) for n in lengths)
        + " | Overall | BM25 Recall |"
    )
    sep = "| :--- | " + " | ".join(":---:" for _ in lengths) + " | :---: | :---: |"
    lines.extend([header, sep])
    for fam in families:
        row_cells = []
        for length in lengths:
            cell = summary["matrix"].get(fam, {}).get(str(length))
            if cell is None:
                row_cells.append("–")
            else:
                row_cells.append(f"{_fmt_pct(cell['pass_rate'])} ({cell['count']})")
        fam_stats = summary["by_family"][fam]
        lines.append(
            f"| `{_md_cell(fam)}` | "
            + " | ".join(row_cells)
            + f" | **{_fmt_pct(fam_stats['pass_rate'])}** | {_fmt_pct(fam_stats['bm25_recall'])} |"
        )
    lines.append("")

    # 2. Scaling & Latency by Context Length
    lines.append("## Scaling & Latency by Context Length")
    lines.append("")
    lines.append(
        "| Context Length | Runs | Pass Rate | Mean Score | BM25 Recall | Median TTFT | Median Total | Input Tokens |"
    )
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for length in lengths:
        st = summary["by_length"][str(length)]
        lines.append(
            f"| {_fmt_tokens(length)} | {st['count']} | {_fmt_pct(st['pass_rate'])} | "
            f"{_fmt_pct(st['mean_score'])} | {_fmt_pct(st['bm25_recall'])} | "
            f"{_fmt_sec(st['median_ttft_s'])} | {_fmt_sec(st['median_total_s'])} | "
            f"{st['input_tokens']:,} |"
        )
    lines.append("")

    # 3. Reasoning Effort Breakdown
    if summary.get("by_effort"):
        lines.append("## Reasoning Effort Ablation")
        lines.append("")
        lines.append(
            "| Effort | Runs | Pass Rate | Mean Score | Avg Reasoning Tokens | Median TTFT |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
        for eff, st in summary["by_effort"].items():
            lines.append(
                f"| `{_md_cell(eff)}` | {st['count']} | {_fmt_pct(st['pass_rate'])} | "
                f"{_fmt_pct(st['mean_score'])} | {st['avg_reasoning_tokens']:.1f} | "
                f"{_fmt_sec(st['median_ttft_s'])} |"
            )
        lines.append("")

    # 4. Failure Mode Taxonomy
    if summary.get("failure_modes"):
        lines.append("## Failure Mode Taxonomy")
        lines.append("")
        lines.append("| Failure Mode | Count |")
        lines.append("| :--- | :---: |")
        for mode, count in summary["failure_modes"].items():
            lines.append(f"| `{_md_cell(mode)}` | {count} |")
        lines.append("")

    return "\n".join(lines)


def _cell_color(rate: float) -> tuple[str, str]:
    """Return (fill_hex, text_hex) for an accuracy score in [0, 1]."""
    if rate >= 0.85:
        return ("#15803d", "#ffffff")
    if rate >= 0.65:
        return ("#4d7c0f", "#ffffff")
    if rate >= 0.45:
        return ("#ca8a04", "#111827")
    if rate >= 0.25:
        return ("#ea580c", "#ffffff")
    return ("#b91c1c", "#ffffff")


def render_svg_heatmap(
    summary: dict[str, Any],
    *,
    title: str = "SparseProbe – Ultra-Long Context Accuracy Heatmap",
) -> str:
    """Render a standalone, GitHub-README-compatible SVG accuracy heatmap."""
    lengths: list[int] = summary.get("context_lengths") or []
    families: list[str] = summary.get("families") or []

    left_w = 175
    cell_w = 112
    cell_h = 54
    right_w = 128
    top_h = 96
    bottom_h = 56

    cols = max(1, len(lengths))
    rows = max(1, len(families))
    width = left_w + cols * cell_w + right_w + 24
    height = top_h + rows * cell_h + bottom_h

    tok = summary["tokens"]["total_tokens"]
    subtitle = (
        f"Models: {', '.join(summary.get('models') or ['unknown'])}  •  "
        f"Total Tokens: {tok:,} ({_fmt_tokens(tok)})  •  "
        f"Pass Rate: {_fmt_pct(summary['overall']['pass_rate'])} vs BM25 Recall: {_fmt_pct(summary['overall']['bm25_recall'])}"
    )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#0f172a" rx="12"/>',
        f'<text x="24" y="34" fill="#f8fafc" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="18" font-weight="700">{_xml_escape(title)}</text>',
        f'<text x="24" y="56" fill="#94a3b8" font-family="ui-sans-serif, system-ui, -apple-system, sans-serif" font-size="12">{_xml_escape(subtitle)}</text>',
    ]

    # Column headers
    for c, length in enumerate(lengths):
        cx = left_w + c * cell_w + cell_w // 2
        parts.append(
            f'<text x="{cx}" y="{top_h - 14}" text-anchor="middle" fill="#cbd5e1" '
            f'font-family="ui-monospace, monospace" font-size="12" font-weight="600">{_xml_escape(_fmt_tokens(length))}</text>'
        )
    bm25_x = left_w + cols * cell_w + right_w // 2
    parts.append(
        f'<text x="{bm25_x}" y="{top_h - 14}" text-anchor="middle" fill="#38bdf8" '
        f'font-family="ui-monospace, monospace" font-size="12" font-weight="700">BM25 RAG</text>'
    )

    # Rows
    for r, fam in enumerate(families):
        y = top_h + r * cell_h
        parts.append(
            f'<text x="{left_w - 14}" y="{y + cell_h // 2 + 4}" text-anchor="end" fill="#e2e8f0" '
            f'font-family="ui-monospace, monospace" font-size="12" font-weight="600">{_xml_escape(fam)}</text>'
        )
        for c, length in enumerate(lengths):
            x = left_w + c * cell_w
            cell = summary["matrix"].get(fam, {}).get(str(length))
            if cell is None:
                fill, fg, label = "#1e293b", "#64748b", "–"
            else:
                fill, fg = _cell_color(cell["pass_rate"])
                label = f"{cell['pass_rate'] * 100:.0f}% (n={cell['count']})"
            parts.append(
                f'<rect x="{x + 4}" y="{y + 4}" width="{cell_w - 8}" height="{cell_h - 8}" rx="6" fill="{fill}"/>'
            )
            parts.append(
                f'<text x="{x + cell_w // 2}" y="{y + cell_h // 2 + 5}" text-anchor="middle" fill="{fg}" '
                f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">{_xml_escape(label)}</text>'
            )

        # BM25 recall comparison cell
        bm25_val = summary["by_family"].get(fam, {}).get("bm25_recall")
        bx = left_w + cols * cell_w
        if bm25_val is None:
            bfill, bfg, blabel = "#1e293b", "#64748b", "n/a"
        else:
            bfill, bfg = _cell_color(bm25_val)
            blabel = f"{bm25_val * 100:.0f}%"
        parts.append(
            f'<rect x="{bx + 10}" y="{y + 4}" width="{right_w - 20}" height="{cell_h - 8}" rx="6" fill="{bfill}" stroke="#38bdf8" stroke-width="1.5"/>'
        )
        parts.append(
            f'<text x="{bx + right_w // 2}" y="{y + cell_h // 2 + 5}" text-anchor="middle" fill="{bfg}" '
            f'font-family="ui-sans-serif, system-ui, sans-serif" font-size="13" font-weight="700">{_xml_escape(blabel)}</text>'
        )

    # Footer note
    parts.append(
        f'<text x="24" y="{height - 18}" fill="#64748b" font-family="ui-sans-serif, system-ui, sans-serif" font-size="11">'
        "Generated by sparseprobe – Native Sparse Attention exact pass rate vs. BM25 Top-K chunk recall"
        "</text>"
    )
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
