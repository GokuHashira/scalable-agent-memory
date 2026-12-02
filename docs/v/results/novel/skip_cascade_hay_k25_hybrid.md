# Skipping the query encoder: bm25-hay_k25-seed0-warm vs hybrid-hay_k25-seed0-warm

Cheap plan `bm25-hay_k25-seed0-warm`, full plan `hybrid-hay_k25-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.943 | +0.000 [+0.000, +0.000] | 0.943 | +0.000 | 28.8 |
| always cheap | 100.0% | 0.834 | -0.109 [-0.171, -0.055] | 0.834 | -0.067 | 1.5 |
| oracle on turn_recall@20 | 81.8% | 0.943 | +0.000 [+0.000, +0.000] | 0.853 | -0.024 | 6.5 |
| bm25_margin >= 0.1 (AgentIR) | 50.6% | 0.894 | -0.049 [-0.092, -0.013] | 0.887 | -0.045 | 15.0 |
| bm25_margin >= 0.205 (dev-tuned, loss <= 0.0) | 29.9% | 0.923 | -0.019 [-0.052, +0.000] | 0.910 | -0.019 | 20.7 |
| bm25_margin >= 0.205 (dev-tuned, loss <= 0.01) | 29.9% | 0.923 | -0.019 [-0.052, +0.000] | 0.910 | -0.019 | 20.7 |
| bm25_margin >= 0.1882 (dev-tuned, loss <= 0.02) | 31.2% | 0.913 | -0.030 [-0.069, +0.000] | 0.909 | -0.026 | 20.3 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.943 | +0.000 [+0.000, +0.000] | 0.943 | +0.000 | 28.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.943 | +0.000 [+0.000, +0.000] | 0.943 | +0.000 | 28.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.943 | +0.000 [+0.000, +0.000] | 0.943 | +0.000 | 28.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.943 | 0.943 | 0.943 | 0.923 | 0.913 | 0.894 | 0.881 | 0.878 | 0.865 | 0.843 | 0.834 |
| session_concentration | 0.943 | 0.923 | 0.923 | 0.913 | 0.906 | 0.900 | 0.889 | 0.878 | 0.865 | 0.852 | 0.834 |
