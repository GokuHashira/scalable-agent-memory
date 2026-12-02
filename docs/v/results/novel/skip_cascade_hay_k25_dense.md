# Skipping the query encoder: bm25-hay_k25-seed0-warm vs dense-hay_k25-seed0-warm

Cheap plan `bm25-hay_k25-seed0-warm`, full plan `dense-hay_k25-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.978 | +0.000 [+0.000, +0.000] | 0.978 | +0.000 | 27.7 |
| always cheap | 100.0% | 0.834 | -0.144 [-0.215, -0.078] | 0.834 | -0.070 | 1.5 |
| oracle on turn_recall@20 | 76.6% | 0.984 | +0.006 [+0.000, +0.019] | 0.867 | -0.006 | 7.6 |
| bm25_margin >= 0.1 (AgentIR) | 50.6% | 0.918 | -0.060 [-0.105, -0.023] | 0.905 | -0.045 | 14.5 |
| bm25_margin >= 0.205 (dev-tuned, loss <= 0.0) | 29.9% | 0.958 | -0.019 [-0.052, +0.000] | 0.935 | -0.013 | 20.0 |
| bm25_margin >= 0.205 (dev-tuned, loss <= 0.01) | 29.9% | 0.958 | -0.019 [-0.052, +0.000] | 0.935 | -0.013 | 20.0 |
| bm25_margin >= 0.1882 (dev-tuned, loss <= 0.02) | 31.2% | 0.948 | -0.030 [-0.069, +0.000] | 0.933 | -0.019 | 19.6 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.978 | +0.000 [+0.000, +0.000] | 0.978 | +0.000 | 27.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.978 | +0.000 [+0.000, +0.000] | 0.978 | +0.000 | 27.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.978 | +0.000 [+0.000, +0.000] | 0.978 | +0.000 | 27.7 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.978 | 0.978 | 0.978 | 0.958 | 0.944 | 0.918 | 0.905 | 0.891 | 0.865 | 0.850 | 0.834 |
| session_concentration | 0.978 | 0.958 | 0.965 | 0.955 | 0.948 | 0.942 | 0.924 | 0.905 | 0.892 | 0.879 | 0.834 |
