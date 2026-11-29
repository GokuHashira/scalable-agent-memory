# Skipping the query encoder: bm25-locomo-seed0-warm vs dense-locomo-seed0-warm

Cheap plan `bm25-locomo-seed0-warm`, full plan `dense-locomo-seed0-warm`. Thresholds tuned on 306 dev questions, scored on 1230 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.390 | +0.000 [+0.000, +0.000] | 0.390 | +0.000 | 17.4 |
| always cheap | 100.0% | 0.558 | +0.168 [+0.139, +0.197] | 0.558 | +0.033 | 0.9 |
| oracle on turn_recall@20 | 89.4% | 0.637 | +0.247 [+0.224, +0.270] | 0.540 | +0.049 | 2.6 |
| bm25_margin >= 0.1 (AgentIR) | 61.2% | 0.498 | +0.108 [+0.084, +0.132] | 0.493 | +0.023 | 7.2 |
| bm25_margin >= 0.003371 (dev-tuned, loss <= 0.0) | 97.9% | 0.557 | +0.167 [+0.138, +0.196] | 0.554 | +0.035 | 1.2 |
| bm25_margin >= 0.003371 (dev-tuned, loss <= 0.01) | 97.9% | 0.557 | +0.167 [+0.138, +0.196] | 0.554 | +0.035 | 1.2 |
| bm25_margin >= 0.003371 (dev-tuned, loss <= 0.02) | 97.9% | 0.557 | +0.167 [+0.138, +0.196] | 0.554 | +0.035 | 1.2 |
| session_concentration >= 0.1 (dev-tuned, loss <= 0.0) | 100.0% | 0.558 | +0.168 [+0.139, +0.197] | 0.558 | +0.033 | 0.9 |
| session_concentration >= 0.1 (dev-tuned, loss <= 0.01) | 100.0% | 0.558 | +0.168 [+0.139, +0.197] | 0.558 | +0.033 | 0.9 |
| session_concentration >= 0.1 (dev-tuned, loss <= 0.02) | 100.0% | 0.558 | +0.168 [+0.139, +0.197] | 0.558 | +0.033 | 0.9 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.390 | 0.410 | 0.429 | 0.453 | 0.467 | 0.483 | 0.498 | 0.515 | 0.534 | 0.547 | 0.558 |
| session_concentration | 0.390 | 0.401 | 0.427 | 0.437 | 0.453 | 0.474 | 0.494 | 0.494 | 0.504 | 0.532 | 0.558 |
