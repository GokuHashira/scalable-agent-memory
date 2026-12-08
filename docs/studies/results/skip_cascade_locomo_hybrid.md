# Skipping the query encoder: bm25-locomo-seed0-warm vs hybrid-locomo-seed0-warm

Cheap plan `bm25-locomo-seed0-warm`, full plan `hybrid-locomo-seed0-warm`. Thresholds tuned on 306 dev questions, scored on 1230 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.751 | +0.000 [+0.000, +0.000] | 0.751 | +0.000 | 29.1 |
| always cheap | 100.0% | 0.583 | -0.169 [-0.189, -0.149] | 0.583 | -0.044 | 1.2 |
| oracle on turn_recall@20 | 75.9% | 0.760 | +0.008 [+0.004, +0.013] | 0.623 | -0.005 | 7.9 |
| bm25_margin >= 0.1 (AgentIR) | 59.1% | 0.656 | -0.096 [-0.112, -0.080] | 0.652 | -0.022 | 12.6 |
| bm25_margin >= 0.6757 (dev-tuned, loss <= 0.0) | 0.2% | 0.751 | +0.000 [+0.000, +0.000] | 0.751 | +0.000 | 29.0 |
| bm25_margin >= 0.4385 (dev-tuned, loss <= 0.01) | 6.7% | 0.742 | -0.010 [-0.015, -0.005] | 0.740 | -0.002 | 27.2 |
| bm25_margin >= 0.3412 (dev-tuned, loss <= 0.02) | 14.3% | 0.732 | -0.020 [-0.028, -0.012] | 0.727 | -0.002 | 25.1 |
| session_concentration >= 0.6 (dev-tuned, loss <= 0.0) | 1.1% | 0.751 | -0.001 [-0.002, +0.000] | 0.750 | +0.000 | 28.7 |
| session_concentration >= 0.5 (dev-tuned, loss <= 0.01) | 3.3% | 0.745 | -0.007 [-0.011, -0.002] | 0.746 | -0.001 | 28.1 |
| session_concentration >= 0.4 (dev-tuned, loss <= 0.02) | 13.1% | 0.735 | -0.017 [-0.024, -0.010] | 0.729 | -0.001 | 25.4 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.751 | 0.737 | 0.726 | 0.713 | 0.696 | 0.675 | 0.653 | 0.635 | 0.621 | 0.603 | 0.583 |
| session_concentration | 0.751 | 0.740 | 0.723 | 0.706 | 0.690 | 0.672 | 0.654 | 0.639 | 0.620 | 0.600 | 0.583 |
