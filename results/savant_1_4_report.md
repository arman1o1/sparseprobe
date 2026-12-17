# SparseProbe: SubQ Savant 1.4 (110.2M Tokens, 128K–4.07M Context)

- **Model(s):** `subq-savant-1.4`
- **Completed Probes:** 85 / 85 (errors: 0)
- **Total Tokens Processed:** **110,226,830** (110.23M) – input: 110,181,615, output: 45,215, reasoning: 43,024
- **Overall Exact Pass Rate:** **97.7%** (mean score: 98.7%)
- **BM25 Top-K Baseline Needle Recall:** 54.4%

## Accuracy Matrix (Context Length × Probe Family)

| Probe Family | 128K | 512K | 1.00M | 2.00M | 3.50M | Overall | BM25 Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `global_audit` | 75.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (3) | **95.2%** | 61.1% |
| `state_drift` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 66.7% (3) | **95.2%** | 63.9% |
| `semantic_link` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (3) | **100.0%** | 0.0% |
| `multihop_chain` | 100.0% (4) | 100.0% (4) | 100.0% (6) | 100.0% (4) | 100.0% (4) | **100.0%** | 90.9% |

## Scaling & Latency by Context Length

| Context Length | Runs | Pass Rate | Mean Score | BM25 Recall | Median TTFT | Median Total | Input Tokens |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 128K | 16 | 93.8% | 99.4% | 43.8% | 3.90s | 6.38s | 2,094,083 |
| 512K | 16 | 100.0% | 100.0% | 60.1% | 11.53s | 13.50s | 8,365,020 |
| 1.00M | 24 | 100.0% | 100.0% | 54.9% | 22.42s | 25.89s | 24,501,744 |
| 2.00M | 16 | 100.0% | 100.0% | 58.4% | 46.74s | 50.70s | 32,665,252 |
| 3.50M | 13 | 92.3% | 92.3% | 54.8% | 81.56s | 82.70s | 42,555,516 |

## Reasoning Effort Ablation

| Effort | Runs | Pass Rate | Mean Score | Avg Reasoning Tokens | Median TTFT |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `high` | 13 | 100.0% | 100.0% | 448.4 | 32.77s |
| `low` | 72 | 97.2% | 98.5% | 516.6 | 18.33s |

## Failure Mode Taxonomy

| Failure Mode | Count |
| :--- | :---: |
| `partial_recall_missed_violations` | 1 |
| `empty_response` | 1 |
