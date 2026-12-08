# Skipping the query encoder: bm25-locomo-seed0-warm vs dense-locomo-seed0-warm

Cheap plan `bm25-locomo-seed0-warm`, full plan `dense-locomo-seed0-warm`. Thresholds tuned on 306 dev questions, scored on 1230 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.747 | +0.000 [+0.000, +0.000] | 0.747 | +0.000 | 28.4 |
| always cheap | 100.0% | 0.583 | -0.164 [-0.191, -0.138] | 0.583 | -0.023 | 1.2 |
| oracle on turn_recall@20 | 70.6% | 0.808 | +0.062 [+0.049, +0.074] | 0.631 | +0.021 | 9.3 |
| bm25_margin >= 0.1 (AgentIR) | 59.1% | 0.652 | -0.095 [-0.115, -0.075] | 0.650 | -0.016 | 12.2 |
| bm25_margin >= 0.4385 (dev-tuned, loss <= 0.0) | 6.7% | 0.740 | -0.007 [-0.014, -0.001] | 0.736 | -0.001 | 26.6 |
| bm25_margin >= 0.3898 (dev-tuned, loss <= 0.01) | 10.1% | 0.734 | -0.013 [-0.021, -0.005] | 0.730 | -0.000 | 25.6 |
| bm25_margin >= 0.3166 (dev-tuned, loss <= 0.02) | 17.2% | 0.728 | -0.018 [-0.029, -0.009] | 0.718 | -0.001 | 23.7 |
| session_concentration >= 0.5 (dev-tuned, loss <= 0.0) | 3.3% | 0.745 | -0.002 [-0.008, +0.003] | 0.741 | +0.001 | 27.5 |
| session_concentration >= 0.5 (dev-tuned, loss <= 0.01) | 3.3% | 0.745 | -0.002 [-0.008, +0.003] | 0.741 | +0.001 | 27.5 |
| session_concentration >= 0.4 (dev-tuned, loss <= 0.02) | 13.1% | 0.737 | -0.010 [-0.019, +0.000] | 0.725 | +0.001 | 24.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.747 | 0.734 | 0.726 | 0.714 | 0.694 | 0.671 | 0.649 | 0.630 | 0.618 | 0.601 | 0.583 |
| session_concentration | 0.747 | 0.743 | 0.724 | 0.704 | 0.687 | 0.668 | 0.648 | 0.630 | 0.611 | 0.595 | 0.583 |
