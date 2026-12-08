# Skipping the query encoder: bm25-hay_k50-seed0-warm vs dense-hay_k50-seed0-warm

Cheap plan `bm25-hay_k50-seed0-warm`, full plan `dense-hay_k50-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.971 | +0.000 [+0.000, +0.000] | 0.971 | +0.000 | 26.9 |
| always cheap | 100.0% | 0.788 | -0.183 [-0.267, -0.104] | 0.788 | -0.098 | 2.3 |
| oracle on turn_recall@20 | 75.3% | 0.977 | +0.006 [+0.000, +0.019] | 0.833 | -0.006 | 8.4 |
| bm25_margin >= 0.1 (AgentIR) | 46.8% | 0.906 | -0.065 [-0.120, -0.019] | 0.885 | -0.030 | 15.5 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.0) | 35.1% | 0.926 | -0.045 [-0.093, -0.009] | 0.907 | -0.011 | 18.4 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.01) | 35.1% | 0.926 | -0.045 [-0.093, -0.009] | 0.907 | -0.011 | 18.4 |
| bm25_margin >= 0.2033 (dev-tuned, loss <= 0.02) | 35.1% | 0.926 | -0.045 [-0.093, -0.009] | 0.907 | -0.011 | 18.4 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.971 | +0.000 [+0.000, +0.000] | 0.971 | +0.000 | 26.9 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.971 | +0.000 [+0.000, +0.000] | 0.971 | +0.000 | 26.9 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.971 | +0.000 [+0.000, +0.000] | 0.971 | +0.000 | 26.9 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.971 | 0.971 | 0.958 | 0.949 | 0.913 | 0.900 | 0.900 | 0.891 | 0.858 | 0.828 | 0.788 |
| session_concentration | 0.971 | 0.952 | 0.952 | 0.952 | 0.915 | 0.900 | 0.896 | 0.865 | 0.850 | 0.824 | 0.788 |
