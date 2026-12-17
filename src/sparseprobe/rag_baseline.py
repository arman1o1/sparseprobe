"""Pure-Python BM25 Top-K chunk retrieval baseline for Sparse Attention vs. RAG comparison."""

from __future__ import annotations

import math
import re
from collections import Counter

from sparseprobe.schema import ProbeSpec, validate_finite_float, validate_positive_int

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "did",
        "do",
        "during",
        "for",
        "from",
        "in",
        "inside",
        "into",
        "is",
        "it",
        "its",
        "near",
        "not",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "under",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _chunk_text_line_aware(body: str, chunk_chars: int) -> list[str]:
    """Split text into chunks along line boundaries so single-line needles stay intact."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0
    overlap = min(256, chunk_chars // 4)
    step = max(1, chunk_chars - overlap)

    for line in body.splitlines(keepends=True):
        if len(line) > chunk_chars:
            if buf:
                chunks.append("".join(buf))
                buf.clear()
                buf_len = 0
            for start in range(0, len(line), step):
                chunks.append(line[start : start + chunk_chars])
                if start + chunk_chars >= len(line):
                    break
            continue
        if buf and buf_len + len(line) > chunk_chars:
            chunks.append("".join(buf))
            buf.clear()
            buf_len = 0
        buf.append(line)
        buf_len += len(line)

    if buf:
        chunks.append("".join(buf))
    return chunks


def evaluate_bm25_recall(
    probe: ProbeSpec,
    *,
    chunk_chars: int = 1600,
    top_k: int = 8,
    k1: float = 1.5,
    b: float = 0.75,
) -> float:
    """Measure the fraction of ground-truth needle snippets retrieved in BM25 Top-K chunks.

    Fast enough to run across 3.8M-token prompts (~8,000 chunks) in under ~0.5 seconds
    by scoring only chunks containing at least one query term.
    """
    validate_positive_int(chunk_chars, "chunk_chars", min_value=128)
    validate_positive_int(top_k, "top_k", min_value=1)
    k1_val = validate_finite_float(k1, "k1", min_value=0.0)
    b_val = validate_finite_float(b, "b", min_value=0.0, max_value=1.0)

    if not probe.needle_snippets:
        return 1.0

    # Strip the trailing question so BM25 cannot trivially match the question itself.
    body = probe.prompt
    q_idx = body.rfind(probe.question)
    if q_idx > 0:
        body = body[:q_idx]

    raw_q_tokens = _tokenize(probe.question)
    if not raw_q_tokens:
        return 0.0
    query_terms = {tok for tok in raw_q_tokens if tok not in _STOPWORDS} or set(raw_q_tokens)

    chunks = _chunk_text_line_aware(body, chunk_chars)
    n_docs = len(chunks)
    if n_docs == 0:
        return 0.0

    # Build sparse term counts only for query terms to stay fast on multi-million-token contexts.
    doc_term_freqs: list[dict[str, int]] = []
    doc_lens: list[int] = []
    df: Counter[str] = Counter()

    for chunk in chunks:
        words = _TOKEN_RE.findall(chunk.lower())
        doc_lens.append(len(words))
        tf: dict[str, int] = {}
        for w in words:
            if w in query_terms:
                tf[w] = tf.get(w, 0) + 1
        for term in tf:
            df[term] += 1
        doc_term_freqs.append(tf)

    avgdl = sum(doc_lens) / n_docs if n_docs else 1.0
    if avgdl <= 0.0:
        return 0.0

    scored: list[tuple[float, int]] = []
    for idx, tf in enumerate(doc_term_freqs):
        if not tf:
            continue
        dl = doc_lens[idx]
        score = 0.0
        for term, freq in tf.items():
            n_q = df[term]
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = freq + k1_val * (1.0 - b_val + b_val * (dl / avgdl))
            score += idf * (freq * (k1_val + 1.0)) / denom
        scored.append((score, idx))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_chunks = [chunks[idx] for _, idx in scored[:top_k]]

    hits = sum(
        1 for needle in probe.needle_snippets if any(needle in chunk for chunk in top_chunks)
    )
    return round(hits / len(probe.needle_snippets), 4)
