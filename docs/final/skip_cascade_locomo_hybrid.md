# Skipping the query encoder: bm25-locomo-seed0-warm vs hybrid-locomo-seed0-warm

Cheap plan `bm25-locomo-seed0-warm`, full plan `hybrid-locomo-seed0-warm`. Thresholds tuned on 306 dev questions, scored on 1230 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.751 | +0.000 [+0.000, +0.000] | 0.751 | +0.000 | 18.2 |
| always cheap | 100.0% | 0.583 | -0.168 [-0.188, -0.149] | 0.583 | -0.043 | 0.9 |
| oracle on turn_recall@20 | 75.9% | 0.759 | +0.008 [+0.004, +0.013] | 0.623 | -0.004 | 5.1 |
| bm25_margin >= 0.1 (AgentIR) | 59.1% | 0.656 | -0.095 [-0.111, -0.080] | 0.651 | -0.022 | 8.0 |
| bm25_margin >= 0.6757 (dev-tuned, loss <= 0.0) | 0.2% | 0.751 | +0.000 [+0.000, +0.000] | 0.751 | +0.000 | 18.2 |
| bm25_margin >= 0.4385 (dev-tuned, loss <= 0.01) | 6.7% | 0.741 | -0.010 [-0.015, -0.005] | 0.740 | -0.002 | 17.0 |
| bm25_margin >= 0.3412 (dev-tuned, loss <= 0.02) | 14.3% | 0.731 | -0.020 [-0.028, -0.012] | 0.727 | -0.002 | 15.7 |
| session_concentration >= 0.6 (dev-tuned, loss <= 0.0) | 1.1% | 0.750 | -0.001 [-0.002, +0.000] | 0.749 | +0.000 | 18.0 |
| session_concentration >= 0.5 (dev-tuned, loss <= 0.01) | 3.3% | 0.745 | -0.007 [-0.011, -0.002] | 0.745 | -0.001 | 17.6 |
| session_concentration >= 0.4 (dev-tuned, loss <= 0.02) | 13.1% | 0.734 | -0.017 [-0.024, -0.010] | 0.729 | -0.001 | 15.9 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.751 | 0.736 | 0.725 | 0.713 | 0.695 | 0.675 | 0.653 | 0.635 | 0.621 | 0.603 | 0.583 |
| session_concentration | 0.751 | 0.740 | 0.723 | 0.706 | 0.689 | 0.672 | 0.654 | 0.639 | 0.620 | 0.600 | 0.583 |
