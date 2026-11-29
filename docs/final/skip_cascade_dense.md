# Skipping the query encoder: bm25-lme_s-seed0-warm vs dense-lme_s-seed0-warm

Cheap plan `bm25-lme_s-seed0-warm`, full plan `dense-lme_s-seed0-warm`. Thresholds tuned on 94 dev questions, scored on 376 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.953 | +0.000 [+0.000, +0.000] | 0.953 | +0.000 | 362.5 |
| always cheap | 100.0% | 0.763 | -0.190 [-0.228, -0.152] | 0.763 | -0.077 | 2.3 |
| oracle on turn_recall@20 | 71.5% | 0.965 | +0.012 [+0.004, +0.023] | 0.817 | -0.003 | 106.2 |
| bm25_margin >= 0.1 (AgentIR) | 53.2% | 0.875 | -0.078 [-0.103, -0.053] | 0.852 | -0.021 | 164.8 |
| bm25_margin >= 0.3573 (dev-tuned, loss <= 0.0) | 11.7% | 0.945 | -0.008 [-0.016, -0.001] | 0.930 | -0.004 | 317.3 |
| bm25_margin >= 0.2832 (dev-tuned, loss <= 0.01) | 16.8% | 0.938 | -0.015 [-0.027, -0.005] | 0.921 | -0.004 | 298.8 |
| bm25_margin >= 0.2448 (dev-tuned, loss <= 0.02) | 21.8% | 0.937 | -0.016 [-0.029, -0.004] | 0.911 | -0.008 | 280.1 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.953 | +0.000 [+0.000, +0.000] | 0.953 | +0.000 | 362.5 |
| session_concentration >= 0.875 (dev-tuned, loss <= 0.01) | 5.1% | 0.947 | -0.005 [-0.012, +0.000] | 0.943 | -0.003 | 341.8 |
| session_concentration >= 0.7 (dev-tuned, loss <= 0.02) | 14.9% | 0.929 | -0.024 [-0.039, -0.011] | 0.924 | -0.007 | 307.5 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.953 | 0.949 | 0.938 | 0.926 | 0.909 | 0.883 | 0.867 | 0.849 | 0.824 | 0.795 | 0.763 |
| session_concentration | 0.953 | 0.933 | 0.921 | 0.903 | 0.879 | 0.868 | 0.846 | 0.833 | 0.816 | 0.800 | 0.763 |
