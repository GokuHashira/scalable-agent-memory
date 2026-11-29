# Skipping the query encoder: bm25-locomo-seed0-warm vs hybrid-locomo-seed0-warm

Cheap plan `bm25-locomo-seed0-warm`, full plan `hybrid-locomo-seed0-warm`. Thresholds tuned on 306 dev questions, scored on 1230 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.571 | +0.000 [+0.000, +0.000] | 0.571 | +0.000 | 17.9 |
| always cheap | 100.0% | 0.558 | -0.013 [-0.031, +0.004] | 0.558 | -0.018 | 0.9 |
| oracle on turn_recall@20 | 91.3% | 0.623 | +0.052 [+0.041, +0.064] | 0.559 | -0.005 | 2.3 |
| bm25_margin >= 0.1 (AgentIR) | 61.2% | 0.566 | -0.005 [-0.019, +0.008] | 0.563 | -0.008 | 7.5 |
| bm25_margin >= 0.3138 (dev-tuned, loss <= 0.0) | 18.1% | 0.570 | -0.001 [-0.007, +0.005] | 0.568 | -0.001 | 14.9 |
| bm25_margin >= 0.01815 (dev-tuned, loss <= 0.01) | 92.4% | 0.560 | -0.011 [-0.028, +0.006] | 0.559 | -0.015 | 2.2 |
| bm25_margin >= 0.003371 (dev-tuned, loss <= 0.02) | 97.9% | 0.557 | -0.013 [-0.031, +0.004] | 0.558 | -0.017 | 1.2 |
| session_concentration >= 0.3 (dev-tuned, loss <= 0.0) | 42.5% | 0.561 | -0.009 [-0.021, +0.002] | 0.565 | -0.007 | 10.7 |
| session_concentration >= 0.3 (dev-tuned, loss <= 0.01) | 42.5% | 0.561 | -0.009 [-0.021, +0.002] | 0.565 | -0.007 | 10.7 |
| session_concentration >= 0.1 (dev-tuned, loss <= 0.02) | 100.0% | 0.558 | -0.013 [-0.031, +0.004] | 0.558 | -0.018 | 0.9 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.571 | 0.570 | 0.570 | 0.572 | 0.568 | 0.568 | 0.569 | 0.567 | 0.565 | 0.562 | 0.558 |
| session_concentration | 0.571 | 0.567 | 0.565 | 0.561 | 0.561 | 0.561 | 0.563 | 0.557 | 0.551 | 0.556 | 0.558 |
