# Skipping the query encoder: bm25-hay_k200-seed0-warm vs dense-hay_k200-seed0-warm

Cheap plan `bm25-hay_k200-seed0-warm`, full plan `dense-hay_k200-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| always cheap | 100.0% | 0.740 | -0.183 [-0.272, -0.097] | 0.740 | -0.097 | 7.1 |
| oracle on turn_recall@20 | 72.7% | 0.943 | +0.019 [+0.000, +0.052] | 0.790 | +0.000 | 14.1 |
| bm25_margin >= 0.1 (AgentIR) | 39.0% | 0.891 | -0.032 [-0.071, +0.000] | 0.852 | -0.006 | 22.0 |
| bm25_margin >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| bm25_margin >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| bm25_margin >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.923 | +0.000 [+0.000, +0.000] | 0.923 | +0.000 | 30.7 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.923 | 0.923 | 0.910 | 0.910 | 0.884 | 0.871 | 0.836 | 0.823 | 0.812 | 0.776 | 0.740 |
| session_concentration | 0.923 | 0.897 | 0.897 | 0.878 | 0.867 | 0.867 | 0.844 | 0.835 | 0.796 | 0.783 | 0.740 |
