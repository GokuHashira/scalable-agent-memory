# Review point 1: is encoder-skipping still an open question?

BM25 first, falling back to dense retrieval (Qwen3-Embedding-0.6B). Turn recall@20 on the test split, thresholds tuned on dev; Δ is paired against always running dense, 95% CI.

| memory | AgentIR rule (margin ≥ 0.10) | BM25 margin, ≤1 pt loss | session concentration, ≤1 pt loss | BM25 margin, ≤2 pt loss | session concentration, ≤2 pt loss | oracle |
|---|---|---|---|---|---|---|
| LongMemEval_S | 53% skipped, -7.8 [-10.4, -5.4] | 17% skipped, -1.5 [-2.7, -0.5] | 5% skipped, -0.5 [-1.2, +0.0] | 20% skipped, -1.6 [-2.9, -0.4] | 15% skipped, -2.4 [-3.9, -1.1] | 71% skipped, +1.2 [+0.4, +2.3] |
| LoCoMo | 59% skipped, -9.5 [-11.5, -7.5] | 10% skipped, -1.3 [-2.1, -0.5] | 3% skipped, -0.2 [-0.8, +0.3] | 17% skipped, -1.8 [-2.9, -0.9] | 13% skipped, -1.0 [-1.9, +0.0] | 71% skipped, +6.2 [+4.9, +7.4] |
| LongMemEval_M questions, 52 sessions | 47% skipped, -6.5 [-12.0, -1.9] | 35% skipped, -4.5 [-9.3, -0.9] | 0% skipped, +0.0 [+0.0, +0.0] | 35% skipped, -4.5 [-9.3, -0.9] | 0% skipped, +0.0 [+0.0, +0.0] | 75% skipped, +0.6 [+0.0, +1.9] |
| same, 102 sessions | 40% skipped, -5.2 [-10.4, -1.3] | 23% skipped, -1.3 [-3.9, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 23% skipped, -1.3 [-3.9, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 74% skipped, +1.5 [+0.0, +3.5] |
| same, 202 sessions | 39% skipped, -3.2 [-7.1, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 73% skipped, +1.9 [+0.0, +5.2] |
| same, full M history | 34% skipped, +0.0 [-3.9, +3.9] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 0% skipped, +0.0 [+0.0, +0.0] | 71% skipped, +5.2 [+1.3, +10.4] |

Whole skip-rate curve (test): mean turn-recall@20 advantage of the BM25 margin over session concentration when both skip the same share of queries, and at how many skip rates each one is ahead.

| memory | test questions | BM25-margin advantage (points) | rates BM25 margin ahead | rates session concentration ahead |
|---|---|---|---|---|
| LongMemEval_S | 376 | +1.5 | 8 | 1 |
| LoCoMo | 1230 | +0.3 | 7 | 2 |
| LongMemEval_M questions, 52 sessions | 77 | +0.7 | 6 | 2 |
| same, 102 sessions | 77 | -0.2 | 3 | 5 |
| same, 202 sessions | 77 | +0.9 | 6 | 3 |
| same, full M history | 77 | +1.7 | 7 | 2 |

## At equal accuracy (end to end, test split)

Same policies, scored by answer accuracy: the BM25 run's answer when the encoder is skipped, the dense run's answer otherwise. Thresholds are the dev-tuned ones from the recall table (≤2 pt recall loss).

| dataset | policy | encodings skipped | accuracy | Δ vs always dense [95% CI] |
|---|---|---|---|---|
| lme_s | AgentIR rule (margin ≥ 0.10) | 53% | 72.2 | -4.5 [-7.8, -1.5] |
| lme_s | bm25_margin ≥ 0.251 (dev-tuned) | 20% | 75.2 | -1.5 [-3.0, +0.0] |
| lme_s | session_concentration ≥ 0.7 (dev-tuned) | 14% | 75.2 | -1.5 [-3.0, +0.0] |
| lme_s | oracle (BM25 answer when it is right) | 86% | 83.5 | +6.8 [+4.5, +9.2] |
| locomo | AgentIR rule (margin ≥ 0.10) | 61% | 58.0 | -4.3 [-6.3, -2.4] |
| locomo | bm25_margin ≥ 0.317 (dev-tuned) | 19% | 61.7 | -0.6 [-1.7, +0.4] |
| locomo | session_concentration ≥ 0.4 (dev-tuned) | 14% | 61.7 | -0.6 [-1.6, +0.4] |
| locomo | oracle (BM25 answer when it is right) | 82% | 72.5 | +10.1 [+8.7, +11.6] |
