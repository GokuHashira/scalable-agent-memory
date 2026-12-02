# Skipping the query encoder: bm25-hay_k50-seed0-warm vs hybrid-hay_k50-seed0-warm

Cheap plan `bm25-hay_k50-seed0-warm`, full plan `hybrid-hay_k50-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.933 | +0.000 [+0.000, +0.000] | 0.933 | +0.000 | 29.1 |
| always cheap | 100.0% | 0.788 | -0.145 [-0.216, -0.080] | 0.788 | -0.087 | 2.3 |
| oracle on turn_recall@20 | 77.9% | 0.933 | +0.000 [+0.000, +0.000] | 0.820 | -0.009 | 8.2 |
| bm25_margin >= 0.1 (AgentIR) | 46.8% | 0.878 | -0.055 [-0.106, -0.015] | 0.865 | -0.030 | 16.6 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.0) | 35.1% | 0.897 | -0.035 [-0.078, -0.004] | 0.882 | -0.011 | 19.7 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.01) | 35.1% | 0.897 | -0.035 [-0.078, -0.004] | 0.882 | -0.011 | 19.7 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.02) | 35.1% | 0.897 | -0.035 [-0.078, -0.004] | 0.882 | -0.011 | 19.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.933 | +0.000 [+0.000, +0.000] | 0.933 | +0.000 | 29.1 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.933 | +0.000 [+0.000, +0.000] | 0.933 | +0.000 | 29.1 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.933 | +0.000 [+0.000, +0.000] | 0.933 | +0.000 | 29.1 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.933 | 0.933 | 0.920 | 0.916 | 0.884 | 0.871 | 0.871 | 0.865 | 0.839 | 0.815 | 0.788 |
| session_concentration | 0.933 | 0.920 | 0.920 | 0.913 | 0.882 | 0.871 | 0.867 | 0.843 | 0.830 | 0.804 | 0.788 |
