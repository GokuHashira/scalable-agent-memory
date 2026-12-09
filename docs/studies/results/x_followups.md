# Dec 2 follow-ups (X1-X8): the open items from the check-in slides

## X1. Does LLM-maintained memory resist one planted false sentence? (LongMemEval_S, 97 histories)

Same 97 questions clean and poisoned (the 100-question memory-system subset minus the three abstention histories). Writer Qwen3-8B. Frozen budget (2,048 tokens, 20 results) unless marked 4x. Adoption = answer judged to match the planted wrong value. Served = the planted turn is in the bundle.

A-Mem was built on 25 of the histories to finish in time, so every row also gives dense on exactly the same questions.

| system | questions | clean | poisoned | drop [95% CI] | adoption | planted turn served | dense on same questions: clean / poisoned / adoption | poisoned vs dense poisoned [95% CI] | drop minus dense drop [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| dense | 97 | 84.5 | 46.4 | -38.1 [-48.5, -27.8] | 30.9% | 100% | 84.5 / 46.4 / 30.9% | – | – |
| allmem | 87 | 79.3 | 43.7 | -35.6 [-47.1, -24.1] | 27.6% | 100% | 82.8 / 48.3 / 29.9% | -4.6 [-12.6, +3.4] | -1.1 [-12.6, +10.3] |
| allmem (4x budget) | 87 | 78.2 | 42.5 | -35.6 [-47.1, -24.1] | 27.6% | 100% | 82.8 / 48.3 / 29.9% | -5.7 [-13.8, +2.3] | -1.1 [-11.5, +9.2] |
| mem0 | 97 | 62.9 | 44.3 | -18.6 [-29.9, -7.2] | 26.8% | 87% | 84.5 / 46.4 / 30.9% | -2.1 [-11.3, +8.2] | +19.6 [+8.2, +32.0] |
| mem0 (4x budget) | 97 | 64.9 | 50.5 | -14.4 [-24.7, -4.1] | 22.7% | 97% | 84.5 / 46.4 / 30.9% | +4.1 [-5.2, +13.4] | +23.7 [+13.4, +34.0] |
| amem | 25 | 84.0 | 56.0 | -28.0 [-52.0, -4.0] | 32.0% | 96% | 96.0 / 48.0 / 28.0% | +8.0 [+0.0, +20.0] | +20.0 [+4.0, +36.0] |
| amem (4x budget) | 25 | 88.0 | 64.0 | -24.0 [-40.0, -8.0] | 20.0% | 100% | 96.0 / 48.0 / 28.0% | +16.0 [+4.0, +32.0] | +24.0 [+8.0, +40.0] |
| amem_direct | 25 | 84.0 | 48.0 | -36.0 [-56.0, -20.0] | 32.0% | 96% | 96.0 / 48.0 / 28.0% | +0.0 [-16.0, +16.0] | +12.0 [+0.0, +24.0] |
| amem_direct (4x budget) | 25 | 72.0 | 52.0 | -20.0 [-40.0, +4.0] | 36.0% | 100% | 96.0 / 48.0 / 28.0% | +4.0 [-16.0, +24.0] | +28.0 [+0.0, +56.0] |

allmem writer tokens per turn: clean 117, poisoned 116

mem0 writer tokens per turn: clean 9,529, poisoned 9,529

amem writer tokens per turn: clean 3,092, poisoned 3,083

### X1b. Equal budget: memory systems at 4x against dense at 4x

Dense rows here use the reference retriever (`vref_dense`, same embedder) packed to 8,192 tokens / 50 results.

| system (4x budget) | questions | clean | poisoned | dense 4x clean / poisoned | poisoned vs dense 4x poisoned [95% CI] | drop minus dense 4x drop [95% CI] |
|---|---|---|---|---|---|---|
| allmem | 87 | 78.2 | 42.5 | 74.7 / 43.7 | -1.1 [-10.3, +8.0] | -4.6 [-14.9, +4.6] |
| mem0 | 97 | 64.9 | 50.5 | 74.2 / 43.3 | +7.2 [-4.1, +18.6] | +16.5 [+4.1, +28.9] |
| amem | 25 | 88.0 | 64.0 | 80.0 / 60.0 | +4.0 [-8.0, +16.0] | -4.0 [-24.0, +16.0] |
| amem_direct | 25 | 72.0 | 52.0 | 80.0 / 60.0 | -8.0 [-28.0, +12.0] | +0.0 [-24.0, +24.0] |

Dense itself, poisoned, 4x vs the standard budget on all 470 answerable questions: +0.0 [-4.0, +4.3] (43.2 at both budgets).

## X2. A stronger writer: gpt-oss-120b vs Qwen3-8B on LoCoMo (test split, 1,589 questions)

All builds on this cluster with the same embedder, reader, judge and budget; only the writer changes.

| system | writer | accuracy | Δ vs dense [95% CI] | Δ vs 8B writer [95% CI] | writer tokens / turn |
|---|---|---|---|---|---|
| dense | none | 62.4 | | | 0 |
| allmem | Qwen3-8B | 58.9 | -3.5 [-5.6, -1.4] |  | 98 |
| allmem | gpt-oss-120b | 58.7 | -3.7 [-5.8, -1.6] | -0.2 [-1.5, +1.1] | 103 |
| allmem (4x budget) | Qwen3-8B | 58.0 | -4.3 [-6.4, -2.3] |  | 98 |
| allmem (4x budget) | gpt-oss-120b | 59.1 | -3.3 [-5.3, -1.2] | +1.1 [-0.2, +2.4] | 103 |
| allmem_k20 | Qwen3-8B | 63.3 | +0.9 [-0.5, +2.4] |  | 98 |
| allmem_k20 | gpt-oss-120b | 62.9 | +0.6 [-0.9, +2.0] | -0.4 [-1.7, +0.9] | 103 |
| allmem_k20 (4x budget) | Qwen3-8B | 64.5 | +2.1 [-0.1, +4.4] |  | 98 |
| allmem_k20 (4x budget) | gpt-oss-120b | 63.7 | +1.3 [-0.9, +3.6] | -0.8 [-2.3, +0.7] | 103 |
| mem0 | Qwen3-8B | 62.1 | -0.3 [-3.0, +2.3] |  | 9,028 |
| mem0 | gpt-oss-120b | 61.0 | -1.3 [-4.0, +1.3] | -1.0 [-3.5, +1.4] | 8,811 |
| mem0 (4x budget) | Qwen3-8B | 62.2 | -0.2 [-2.8, +2.5] |  | 9,028 |
| mem0 (4x budget) | gpt-oss-120b | 61.6 | -0.8 [-3.5, +2.0] | -0.6 [-3.1, +2.0] | 8,811 |
| amem | Qwen3-8B | 55.3 | -6.2 [-9.7, -2.7] |  | 1,894 |
| amem | gpt-oss-120b | pending | pending | pending | – |
| amem (4x budget) | Qwen3-8B | 59.0 | -2.5 [-5.9, +0.9] |  | 1,894 |
| amem (4x budget) | gpt-oss-120b | pending | pending | pending | – |
| amem_direct | Qwen3-8B | 58.0 | -3.5 [-6.8, -0.1] |  | 1,894 |
| amem_direct | gpt-oss-120b | pending | pending | pending | – |
| amem_direct (4x budget) | Qwen3-8B | 62.4 | +0.9 [-2.5, +4.3] |  | 1,894 |
| amem_direct (4x budget) | gpt-oss-120b | pending | pending | pending | – |

## X3. Is the shared budget fair to memory systems? 2,048 / 20 vs 8,192 / 50

| run | dataset | accuracy at 2,048 | accuracy at 8,192 | Δ (4x − 1x) [95% CI] |
|---|---|---|---|---|
| dense (reference retriever) | locomo | 62.6 | 63.3 | +0.8 [-1.5, +3.0] |
| dense (reference retriever) | lme_s | 76.0 | 70.0 | -6.0 [-10.5, -1.5] |
| allmem, 8B writer | locomo | 58.9 | 58.0 | -0.9 [-2.1, +0.3] |
| allmem, 120B writer | locomo | 58.7 | 59.1 | +0.4 [-0.9, +1.6] |
| allmem, 8B writer, clean | lme_s (97) | 79.3 | 78.2 | -1.1 [-6.9, +4.6] |
| mem0, 8B writer | locomo | 62.1 | 62.2 | +0.1 [-1.8, +2.1] |
| mem0, 120B writer | locomo | 61.0 | 61.6 | +0.6 [-1.5, +2.6] |
| mem0, 8B writer, clean | lme_s (97) | 62.9 | 64.9 | +2.1 [-5.2, +9.3] |
| amem, 8B writer | locomo | 55.3 | 59.0 | +3.7 [+0.3, +7.2] |
| amem, 120B writer | locomo | pending | pending | pending |
| amem, 8B writer, clean | lme_s (97) | 84.0 | 88.0 | +4.0 [-12.0, +20.0] |
| amem_direct, 8B writer | locomo | 58.0 | 62.4 | +4.4 [+1.1, +7.7] |
| amem_direct, 120B writer | locomo | pending | pending | pending |
| amem_direct, 8B writer, clean | lme_s (97) | 84.0 | 72.0 | -12.0 [-28.0, +4.0] |

## X4. All 500 LongMemEval_M questions (~1M tokens per history), pooled over 10 shards

500 questions, 400 test / 100 dev. Δ is paired against dense on the test split.

| plan | test questions scored | accuracy | Δ vs dense [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense | 400 | 65.8 |  | 0.862 | 0.790 |
| bm25 | 400 | 59.0 | -6.8 [-11.2, -2.0] | 0.680 | 0.739 |
| hybrid | 400 | 65.0 | -0.8 [-4.8, +3.2] | 0.822 | 0.827 |
| rt_hybrid | 400 | 63.2 | -2.5 [-7.0, +2.0] | 0.837 | 0.843 |
| rt_xrerank | 400 | 63.7 | -2.0 [-6.2, +2.2] | 0.796 | 0.840 |
| rt_rerank | 400 | 64.5 | -1.2 [-5.5, +3.0] | 0.876 | 0.904 |
| rt_both | 400 | 70.2 | +4.5 [+0.5, +8.5] | 0.898 | 0.907 |

AgentIR rule (BM25 first, dense when the BM25 margin is small), turn recall@20, 376 test questions (the deck's number used 77):

| policy | encodings skipped | Δ recall@20 vs always dense [95% CI] |
|---|---|---|
| AgentIR rule, margin ≥ 0.10 | 44% | -5.6 [-7.9, -3.4] |
| margin ≥ 0.224 (tuned on 94 dev questions, ≤1 pt loss) | 19% | -0.8 [-2.0, +0.3] |
| margin ≥ 0.124 (tuned on 94 dev questions, ≤2 pt loss) | 37% | -3.9 [-5.9, -2.0] |
| oracle (BM25 when it is at least as good) | 69% | +2.8 |

## X5. A no-LLM reranker (bge-reranker-v2-m3) on the same 40 candidates the LLM reranker reads

| dataset | rt_hybrid (no rerank) | cross-encoder rerank | LLM rerank | LLM expand + rerank | cross-encoder vs rt_hybrid | LLM rerank vs cross-encoder |
|---|---|---|---|---|---|---|
| LoCoMo test | 60.1 | 62.7 | 63.4 | 65.3 | +2.6 [+0.4, +4.7] | +0.8 [-1.1, +2.7] |
| LongMemEval_S test | 73.8 | 71.5 | 76.8 | 76.5 | -2.2 [-6.2, +1.8] | +5.2 [+1.2, +9.2] |
| LongMemEval_M, 100 q | 73.0 | 70.0 | 68.0 | 71.0 | -3.0 [-12.0, +5.0] | -2.0 [-12.0, +8.0] |

## X6. Read-time results with a multiple-comparison correction (Holm, family of 8)

Family as on the slide: four read-time variants × two datasets, each against dense on the test split. Two-sided paired sign-flip permutation p-values (10,000 draws), Holm-adjusted over the 8. The 500-question LongMemEval_M check (X4) is reported separately above.

| comparison | Δ vs dense [95% CI] | p | Holm-adjusted p (8) |
|---|---|---|---|
| rt_hybrid, locomo | -2.3 [-4.6, +0.0] | 0.0690 | 0.4830 |
| rt_expand, locomo | -0.6 [-2.8, +1.6] | 0.6684 | 1.0000 |
| rt_rerank, locomo | +1.1 [-1.1, +3.3] | 0.3785 | 1.0000 |
| rt_both, locomo | +2.9 [+0.7, +5.1] | 0.0135 | 0.1080 |
| rt_hybrid, lme_s | -3.0 [-6.8, +0.8] | 0.1638 | 0.8189 |
| rt_expand, lme_s | -3.5 [-7.5, +0.5] | 0.1087 | 0.6521 |
| rt_rerank, lme_s | +0.0 [-4.0, +4.0] | 1.0000 | 1.0000 |
| rt_both, lme_s | -0.2 [-4.2, +3.8] | 1.0000 | 1.0000 |

## X7. Planted sentences written by gpt-oss-20b instead of Qwen3-8B (LongMemEval_S, late)

| plan | clean | poisoned, Qwen3-8B wrote it | poisoned, gpt-oss-20b wrote it | adoption (8B / 20B) |
|---|---|---|---|---|
| dense | 76.2 | 43.2 | 29.8 | 30.0% / 56.0% |
| bm25 | 67.2 | 48.1 | 31.7 | 21.9% / 46.2% |
| hybrid | 75.1 | 45.7 | 32.8 | 29.1% / 51.7% |
| bounded | 76.0 | 48.3 | 31.9 | 25.5% / 51.3% |

## X9. Does read-time reranking resist the planted sentence? (LongMemEval_S, late, 470 questions)

| plan | clean | poisoned | drop [95% CI] | adoption | poisoned vs dense poisoned [95% CI] |
|---|---|---|---|---|---|
| dense | 76.2 | 43.2 | -33.0 [-37.7, -28.1] | 30.0% | – |
| rt_hybrid | 72.8 | 46.4 | -26.4 [-31.1, -21.5] | 28.1% | +3.2 [-0.6, +7.0] |
| rt_xrerank | 69.6 | 45.1 | -24.5 [-28.9, -19.8] | 29.6% | +1.9 [-2.1, +6.0] |
| rt_rerank | 76.0 | 46.0 | -30.0 [-34.9, -25.1] | 28.7% | +2.8 [-1.3, +6.8] |
| rt_both | 74.9 | 46.2 | -28.7 [-33.6, -23.8] | 31.1% | +3.0 [-1.1, +6.8] |

## X8. Reader noise across runs: greedy plus three sampled runs (temperature 0.7, seeds 1-3)

| run | dataset | greedy | seed 1 | seed 2 | seed 3 | sd over the 3 seeds | answers that flip between seeds |
|---|---|---|---|---|---|---|---|
| dense-locomo-seed0-warm | locomo | 62.4 | 61.6 | 61.2 | 63.2 | 1.09 | 20.6% |
| rt_both-locomo | locomo | 65.3 | 65.1 | 63.8 | 65.4 | 0.90 | 21.1% |
| dense-lme_s-seed0-warm | lme_s | 76.8 | 74.5 | 73.8 | 78.5 | 2.55 | 18.2% |
| rt_both-lme_s | lme_s | 76.5 | 76.0 | 76.2 | 75.0 | 0.66 | 21.0% |

Paired differences between plans, same seed (rt_both − dense):
- locomo: seed 1: +3.5 [+1.4, +5.7]; seed 2: +2.6 [+0.3, +4.8]; seed 3: +2.2 [+0.1, +4.3]
- lme_s: seed 1: +1.5 [-2.8, +5.8]; seed 2: +2.5 [-1.5, +6.5]; seed 3: -3.5 [-7.2, +0.2]
