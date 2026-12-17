# sparseprobe

**Adversarial sparse-attention vs. retrieval stress-test suite and telemetry harness for ultra-long-context LLMs (128K to 4M+ tokens).**

Standard long-context benchmarks (single-needle NIAH, RULER) mostly test lexical recall – tasks where lightweight BM25 or embedding retrieval can beat native 4M-token sparse attention using orders of magnitude fewer tokens. `sparseprobe` isolates the **opposite regime**: procedurally generated, deterministically verified long-context tasks that separate **native ultra-long-context sparse attention** from **top-K retrieval (RAG)**, while measuring TTFT scaling, reasoning-token overhead, and failure modes up to **4M+ tokens**.

![SparseProbe SubQ Savant 1.4 110.2M-Token Accuracy Heatmap](results/savant_1_4_heatmap.svg)

---

## Live Empirical Benchmark: SubQ Savant 1.4 (110.2M Tokens)

Bundled in [`results/`](results/) is a full **85-probe, 110,226,830-token** empirical evaluation of **`subq-savant-1.4`** (`128K`–`3.50M` target budgets; `99.6K`–`4.07M` actual input tokens) compared head-to-head against a pure-Python BM25 Top-K chunk retriever (`top_k=8`, `chunk_chars=1600`):

- **Total Tokens Processed:** `110,226,830` (`110,181,615` input · `1,269,760` cached · `45,215` output · `43,024` reasoning)
- **Overall Exact Pass Rate:** **97.7%** (mean score **98.7%**) vs. **54.4%** BM25 Top-K needle recall
- **Largest Passing Prompt:** `4,067,923` input tokens (`state_drift`, `reasoning_effort=high`, TTFT `88.33s`, score `1.0`)

### Accuracy Matrix (Context Length × Probe Family)

| Probe Family | 128K | 512K | 1.00M | 2.00M | 3.50M | Overall | BM25 Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `global_audit` | 75.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (3) | **95.2%** | 61.1% |
| `state_drift` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 66.7% (3) | **95.2%** | 63.9% |
| `semantic_link` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (3) | **100.0%** | 0.0% |
| `multihop_chain` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (4) | **100.0%** | 90.9% |

### Scaling & Latency by Context Length

| Context Length | Runs | Pass Rate | Mean Score | BM25 Recall | Median TTFT | Median Total | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 128K | 16 | 93.8% | 99.4% | 43.8% | 3.90s | 6.38s | 2,094,083 |
| 512K | 16 | 100.0% | 100.0% | 60.1% | 11.53s | 13.50s | 8,365,020 |
| 1.00M | 24 | 100.0% | 100.0% | 54.9% | 22.42s | 25.89s | 24,501,744 |
| 2.00M | 16 | 100.0% | 100.0% | 58.4% | 46.74s | 50.70s | 32,665,252 |
| 3.50M | 13 | 92.3% | 92.3% | 54.8% | 81.56s | 82.70s | 42,555,516 |

### Key Takeaways

1. **Zero-lexical-overlap semantic retrieval (`semantic_link`) is where native 4M sparse attention crushes lexical RAG:** Savant 1.4 achieved **100.0% (21/21)** up to 2.72M actual (3.5M target) tokens while BM25 Top-K achieved **0.0%** because distractors intentionally match the query's literal keywords.
2. **Global compound-invariant auditing (`global_audit`) remains rock-solid at 3.75M tokens:** Savant 1.4 found all 6 scattered violations (filtering out 12 near-miss decoys) with **95.2% exact match** (99.6% mean F1) vs. **61.1%** BM25 recall.
3. **Near-linear TTFT scaling across 30× context growth:** Median TTFT scaled smoothly from **3.90s** (128K) → **22.42s** (1M) → **46.74s** (2M) → **81.56s** (3.5M–4.07M).
4. **High reasoning effort holds 100% up to 4.07M tokens:** `reasoning_effort=high` scored **100.0% (13/13)** across 1M–4.07M actual input tokens (including the 4.07M-token `state_drift` probe), matching `reasoning_effort=low` on that 13-probe paired subset (`13/13`, `97.2%` overall across all 72 `low` runs) with comparable reasoning token usage (`448.4` vs. `516.6` avg).

Full raw telemetry and aggregated reports live in:
- [`results/savant_1_4_report.md`](results/savant_1_4_report.md)
- [`results/savant_1_4_summary.json`](results/savant_1_4_summary.json)
- [`results/savant_1_4_runs.jsonl`](results/savant_1_4_runs.jsonl)

---

## Probe Families

Every probe is procedurally generated from a seed (zero external datasets required) and graded by a **100% deterministic Python verifier** (zero LLM-as-judge noise):

| Family | What It Tests | Why It Separates Sparse Attention from RAG |
| :--- | :--- | :--- |
| `global_audit` | Find all 6 records satisfying 3 simultaneous invariants while ignoring 12 near-miss decoys scattered across 5%–95% depth | Top-K retrieval cannot guarantee global recall across millions of tokens |
| `state_drift` | Track a target policy across 7 chronological updates ending with a `VOID_REVERTED_TO_PREVIOUS` recency trap | Tests primacy/recency bias and state-overwrite fidelity |
| `semantic_link` | Retrieve a secret code described via zero-lexical-overlap paraphrase amid keyword-matching distractors | Foils BM25 / lexical search completely (0% BM25 recall) |
| `multihop_chain` | Resolve a 4-hop non-monotonic dependency chain scattered at 11%, 37%, 63%, and 89% depth | Requires multi-hop long-range composition without dropping links |

---

## Quickstart

### Installation

```bash
pip install -e ".[dev]"
```

### 1. Generate a Deterministic Probe Manifest (Offline)

```bash
sparseprobe generate --families all --lengths 128k,512k,1m --seeds 2 -o manifest.json
```

### 2. Run a Live Sweep Against SubQ Savant 1.4 (or Any OpenAI-Compatible Endpoint)

```bash
export SUBQ_API_KEY="your-api-key"

sparseprobe run \
  --families all \
  --lengths 128k,512k,1m,2m,3.5m \
  --seeds 2 \
  --model subq-savant-1.4 \
  --reasoning-effort low \
  --concurrency 2 \
  --tpm-limit 4500000 \
  -o results/my_run.jsonl
```

Features built into `sparseprobe run`:
- Supports both **OpenAI Responses API** (`--api-mode responses`, default) with SSE streaming TTFT and **Chat Completions API** (`--api-mode chat`).
- Built-in **sliding-window TPM pacer** (`--tpm-limit`) and `Retry-After`-aware 429 backoff for multi-million-token API rate limits.
- **Crash-safe JSONL checkpointing & automatic resume** (re-running skips already completed `(probe_id, model, reasoning_effort)` triples).

### 3. Build Markdown Scorecard, Summary JSON, and SVG Heatmap

```bash
sparseprobe report results/savant_1_4_runs.jsonl \
  --title "SparseProbe: SubQ Savant 1.4 (110.2M Tokens, 128K–4.07M Context)" \
  --markdown results/savant_1_4_report.md \
  --summary-json results/savant_1_4_summary.json \
  --svg results/savant_1_4_heatmap.svg
```

### 4. Verify a Candidate Answer Deterministically

```bash
sparseprobe verify --family semantic_link --length 128k --seed 484 --depth 0.15 --answer '{"code": "..."}'
```

---

## Python API

```python
from sparseprobe import evaluate_bm25_recall, generate_probe, verify_answer

probe = generate_probe("semantic_link", target_tokens=128_000, seed=42, depth_fraction=0.65)
bm25_recall = evaluate_bm25_recall(probe, top_k=8)
verdict = verify_answer(probe, f'{{"code": "{probe.ground_truth}"}}')
print(verdict.passed, verdict.score, bm25_recall)
```

---

## Architecture

- `src/sparseprobe/schema.py` – Typed immutable dataclasses (`ProbeSpec`, `VerificationResult`, `ProbeRunRecord`), finite-float validators, and strict JSON serialization (`allow_nan=False`).
- `src/sparseprobe/tokens.py` – Fast $O(N)$ haystack generator capable of synthesizing 4M-token contexts in `<0.3s` in pure Python.
- `src/sparseprobe/probes.py` – Four procedural probe families and deterministic JSON/regex ground-truth verifiers with failure-mode classification.
- `src/sparseprobe/rag_baseline.py` – Pure-Python sparse BM25 Top-K chunk retriever baseline.
- `src/sparseprobe/runner.py` – Async `httpx` runner with SSE TTFT timing, sliding-window TPM rate limiter, retries, and crash-safe JSONL resume.
- `src/sparseprobe/report.py` – Scorecard aggregator, Markdown table renderer, and standalone SVG heatmap generator.
- `src/sparseprobe/cli.py` – Unified CLI (`generate`, `run`, `report`, `verify`).

---

## Development & Testing

All unit tests run **100% offline on CPU** using `httpx.MockTransport` (zero API keys required):

```bash
ruff check src tests
ruff format --check src tests
pytest -v
```

## License

MIT License – see [LICENSE](LICENSE).
