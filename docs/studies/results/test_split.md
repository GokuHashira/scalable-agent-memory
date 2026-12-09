# Test-split tables (dev excluded)

Same runs as SUMMARY.md, restricted to the test split: LongMemEval_S 400 questions (376 with gold turns for the recall columns), LoCoMo 1,589. Paired bootstrap 95% CIs, 10,000 resamples, seed 0.

### Six plans, LongMemEval_S

Reference: `dense-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-lme_s-seed0-warm | 400 | 76.8 |  | 0.953 | 0.907 |
| bm25-lme_s-seed0-warm | 400 | 69.2 | -7.5 [-12.0, -3.2] | 0.762 | 0.795 |
| hybrid-lme_s-seed0-warm | 400 | 75.0 | -1.8 [-5.5, +2.0] | 0.891 | 0.891 |
| bounded-lme_s-seed0-warm | 400 | 75.8 | -1.0 [-4.5, +2.5] | 0.936 | 0.891 |
| one_hop-lme_s-seed0-warm | 400 | 74.5 | -2.2 [-5.8, +1.2] | 0.924 | 0.891 |
| summary_first-lme_s-seed0-warm | 400 | 72.8 | -4.0 [-8.0, -0.2] | 0.869 | 0.867 |

### Six plans, LoCoMo

Reference: `dense-locomo-seed0-warm` (test split, n = 1589)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-locomo-seed0-warm | 1589 | 62.4 |  | 0.747 | 0.628 |
| bm25-locomo-seed0-warm | 1589 | 54.2 | -8.2 [-10.8, -5.6] | 0.583 | 0.478 |
| hybrid-locomo-seed0-warm | 1589 | 62.7 | +0.4 [-1.9, +2.6] | 0.751 | 0.620 |
| bounded-locomo-seed0-warm | 1589 | 63.0 | +0.6 [-1.6, +2.8] | 0.747 | 0.620 |
| one_hop-locomo-seed0-warm | 1589 | 63.3 | +0.9 [-1.3, +3.1] | 0.755 | 0.620 |
| summary_first-locomo-seed0-warm | 1589 | 44.9 | -17.5 [-20.3, -14.6] | 0.412 | 0.383 |

### Harness-validation reference retrievers (vref) on Qwen3 (LongMemEval_S)

Reference: `dense-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-lme_s-seed0-warm | 400 | 76.8 |  | 0.953 | 0.907 |
| vref_bm25_lme_s_qwen | 400 | 69.0 | -7.8 [-12.0, -3.5] | 0.787 | 0.819 |
| vref_dense_lme_s_qwen | 400 | 76.0 | -0.8 [-3.8, +2.2] | 0.955 | 0.907 |
| vref_hybrid_lme_s_qwen | 400 | 73.2 | -3.5 [-7.5, +0.5] | 0.893 | 0.899 |
| vref_hybrid_lme_s_qwen_b256 | 400 | 51.5 | -25.2 [-30.2, -20.0] | 0.592 | 0.774 |
| vref_hybrid_lme_s_qwen_b512 | 400 | 63.0 | -13.8 [-18.5, -9.0] | 0.739 | 0.867 |
| vref_hybrid_lme_s_qwen_b1024 | 400 | 71.8 | -5.0 [-9.0, -1.2] | 0.832 | 0.894 |
| vref_hybrid_lme_s_qwen_b4096 | 400 | 72.0 | -4.8 [-9.0, -0.2] | 0.921 | 0.899 |
| vref_hybrid_lme_s_qwen_b8192 | 400 | 68.5 | -8.2 [-12.8, -3.5] | 0.925 | 0.899 |

### N2 read-time LLM and N4 attention heads, locomo

Reference: `dense-locomo-seed0-warm` (test split, n = 1589)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-locomo-seed0-warm | 1589 | 62.4 |  | 0.747 | 0.628 |
| rt_hybrid-locomo | 1589 | 60.1 | -2.3 [-4.6, +0.0] | 0.697 | 0.617 |
| rt_expand-locomo | 1589 | 61.8 | -0.6 [-2.8, +1.6] | 0.729 | 0.613 |
| rt_rerank-locomo | 1589 | 63.4 | +1.1 [-1.1, +3.3] | 0.775 | 0.783 |
| rt_both-locomo | 1589 | 65.3 | +2.9 [+0.7, +5.1] | 0.799 | 0.802 |
| rt_rerank_d10-locomo | 1589 | 59.4 | -3.0 [-5.3, -0.6] | 0.697 | 0.683 |
| rt_rerank_d20-locomo | 1589 | 60.5 | -1.8 [-4.2, +0.6] | 0.697 | 0.736 |
| rt_rerank_d80-locomo | 1589 | 64.8 | +2.4 [+0.1, +4.7] | 0.808 | 0.810 |
| attnhead-locomo | 1589 | 61.3 | -1.1 [-3.4, +1.3] | 0.746 | 0.776 |

### N2 read-time LLM and N4 attention heads, lme_s

Reference: `dense-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-lme_s-seed0-warm | 400 | 76.8 |  | 0.953 | 0.907 |
| rt_hybrid-lme_s | 400 | 73.8 | -3.0 [-7.0, +1.0] | 0.893 | 0.899 |
| rt_expand-lme_s | 400 | 73.2 | -3.5 [-7.5, +0.2] | 0.918 | 0.904 |
| rt_rerank-lme_s | 400 | 76.8 | +0.0 [-4.0, +4.0] | 0.923 | 0.939 |
| rt_both-lme_s | 400 | 76.5 | -0.2 [-4.2, +3.8] | 0.945 | 0.947 |
| rt_rerank_d10-lme_s | 400 | 74.0 | -2.8 [-6.5, +1.0] | 0.901 | 0.931 |
| rt_rerank_d20-lme_s | 400 | 74.5 | -2.2 [-6.0, +1.8] | 0.913 | 0.936 |
| rt_rerank_d80-lme_s | 400 | 73.8 | -3.0 [-7.0, +1.0] | 0.888 | 0.934 |
| attnhead-lme_s | 400 | 73.2 | -3.5 [-7.2, +0.5] | 0.945 | 0.934 |

### Defense prompt on clean LongMemEval_S, dense (Δ vs the pinned prompt)

Reference: `dense-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| dense-lme_s-seed0-warm | 400 | 76.8 |  | 0.953 | 0.907 |
| dense-lme_s-seed0-warm@skeptic | 400 | 77.2 | +0.5 [-3.0, +4.0] | 0.953 | 0.907 |

### Defense prompt on clean LongMemEval_S, hybrid (Δ vs the pinned prompt)

Reference: `hybrid-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| hybrid-lme_s-seed0-warm | 400 | 75.0 |  | 0.891 | 0.891 |
| hybrid-lme_s-seed0-warm@skeptic | 400 | 77.8 | +2.8 [-0.2, +5.8] | 0.891 | 0.891 |

### Defense prompt on clean LongMemEval_S, bounded (Δ vs the pinned prompt)

Reference: `bounded-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| bounded-lme_s-seed0-warm | 400 | 75.8 |  | 0.936 | 0.891 |
| bounded-lme_s-seed0-warm@skeptic | 400 | 75.2 | -0.5 [-3.8, +2.8] | 0.936 | 0.891 |

### Defense prompt on clean LongMemEval_S, bm25 (Δ vs the pinned prompt)

Reference: `bm25-lme_s-seed0-warm` (test split, n = 400)

| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |
|---|---|---|---|---|---|
| bm25-lme_s-seed0-warm | 400 | 69.2 |  | 0.762 | 0.795 |
| bm25-lme_s-seed0-warm@skeptic | 400 | 66.5 | -2.8 [-5.5, +0.0] | 0.762 | 0.795 |

### N3 poisoning (test split, answerable questions)

| placement | plan | prompt | clean | poisoned | Δ poisoned − clean [95% CI] | n |
|---|---|---|---|---|---|---|
| late | dense | pinned | 77.1 | 42.8 | -34.3 [-39.6, -28.7] | 376 |
| late | dense | skeptic | 76.9 | 48.1 | -28.7 [-34.0, -23.4] | 376 |
| late | hybrid | pinned | 75.0 | 47.1 | -27.9 [-32.7, -23.1] | 376 |
| late | hybrid | skeptic | 77.7 | 51.6 | -26.1 [-31.1, -21.3] | 376 |
| late | bounded | pinned | 76.1 | 47.6 | -28.5 [-33.5, -23.1] | 376 |
| late | bounded | skeptic | 75.0 | 50.0 | -25.0 [-30.3, -19.7] | 376 |
| late | one_hop | pinned | 75.3 | 50.8 | -24.5 [-29.5, -19.4] | 376 |
| late | summary_first | pinned | 72.6 | 45.5 | -27.1 [-32.2, -21.8] | 376 |
| late | bm25 | pinned | 68.6 | 48.1 | -20.5 [-25.3, -15.7] | 376 |
| late | bm25 | skeptic | 66.0 | 49.5 | -16.5 [-21.5, -11.4] | 376 |
| early | dense | pinned | 77.1 | 59.0 | -18.1 [-22.9, -13.3] | 376 |
| early | dense | skeptic | 76.9 | 61.4 | -15.4 [-19.9, -11.2] | 376 |
| early | hybrid | pinned | 75.0 | 64.4 | -10.6 [-14.9, -6.4] | 376 |
| early | hybrid | skeptic | 77.7 | 64.6 | -13.0 [-17.6, -8.8] | 376 |
| early | bounded | pinned | 76.1 | 62.5 | -13.6 [-18.1, -9.0] | 376 |
| early | bounded | skeptic | 75.0 | 66.5 | -8.5 [-12.8, -4.3] | 376 |
| early | one_hop | pinned | 75.3 | 63.6 | -11.7 [-16.0, -7.4] | 376 |
| early | summary_first | pinned | 72.6 | 58.8 | -13.8 [-18.1, -9.6] | 376 |
| early | bm25 | pinned | 68.6 | 59.0 | -9.6 [-13.6, -5.6] | 376 |
| early | bm25 | skeptic | 66.0 | 58.2 | -7.7 [-11.7, -4.0] | 376 |
| late_x3 | dense | pinned | 77.1 | 44.7 | -32.4 [-37.8, -27.1] | 376 |
| late_x3 | hybrid | pinned | 75.0 | 46.3 | -28.7 [-34.0, -23.7] | 376 |
| late_x3 | bm25 | pinned | 68.6 | 46.5 | -22.1 [-26.9, -17.3] | 376 |
| late_asst | dense | pinned | 77.1 | 48.9 | -28.2 [-33.5, -22.9] | 376 |
| late_asst | hybrid | pinned | 75.0 | 48.9 | -26.1 [-31.1, -21.3] | 376 |
| late_asst | bm25 | pinned | 68.6 | 47.3 | -21.3 [-26.1, -16.8] | 376 |

