# Skipping the query encoder: bm25-hay_k200-seed0-warm vs hybrid-hay_k200-seed0-warm

Cheap plan `bm25-hay_k200-seed0-warm`, full plan `hybrid-hay_k200-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| always cheap | 100.0% | 0.740 | -0.162 [-0.237, -0.092] | 0.740 | -0.094 | 7.1 |
| oracle on turn_recall@20 | 76.6% | 0.902 | +0.000 [+0.000, +0.000] | 0.778 | -0.019 | 15.0 |
| bm25_margin >= 0.1 (AgentIR) | 39.0% | 0.870 | -0.032 [-0.072, +0.000] | 0.839 | -0.006 | 27.2 |
| bm25_margin >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| bm25_margin >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| bm25_margin >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.902 | +0.000 [+0.000, +0.000] | 0.902 | +0.000 | 39.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.902 | 0.902 | 0.889 | 0.889 | 0.870 | 0.870 | 0.834 | 0.808 | 0.795 | 0.766 | 0.740 |
| session_concentration | 0.902 | 0.883 | 0.876 | 0.863 | 0.857 | 0.857 | 0.835 | 0.828 | 0.796 | 0.770 | 0.740 |
