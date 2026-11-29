# Skipping the query encoder: bm25-lme_s-seed0-warm vs hybrid-lme_s-seed0-warm

Cheap plan `bm25-lme_s-seed0-warm`, full plan `hybrid-lme_s-seed0-warm`. Thresholds tuned on 94 dev questions, scored on 376 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.891 | +0.000 [+0.000, +0.000] | 0.891 | +0.000 | 370.1 |
| always cheap | 100.0% | 0.763 | -0.128 [-0.158, -0.099] | 0.763 | -0.055 | 2.3 |
| oracle on turn_recall@20 | 79.3% | 0.893 | +0.002 [+0.000, +0.006] | 0.789 | -0.010 | 76.2 |
| bm25_margin >= 0.1 (AgentIR) | 53.2% | 0.836 | -0.055 [-0.075, -0.035] | 0.823 | -0.016 | 168.4 |
| bm25_margin >= 0.3573 (dev-tuned, loss <= 0.0) | 11.7% | 0.888 | -0.003 [-0.007, +0.000] | 0.876 | -0.003 | 322.7 |
| bm25_margin >= 0.2832 (dev-tuned, loss <= 0.01) | 16.8% | 0.883 | -0.008 [-0.017, -0.001] | 0.869 | -0.003 | 303.7 |
| bm25_margin >= 0.2508 (dev-tuned, loss <= 0.02) | 20.5% | 0.882 | -0.009 [-0.019, -0.001] | 0.865 | -0.003 | 289.0 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.891 | +0.000 [+0.000, +0.000] | 0.891 | +0.000 | 370.1 |
| session_concentration >= 0.875 (dev-tuned, loss <= 0.01) | 5.1% | 0.886 | -0.005 [-0.012, +0.000] | 0.884 | -0.003 | 349.9 |
| session_concentration >= 0.5556 (dev-tuned, loss <= 0.02) | 30.3% | 0.858 | -0.033 [-0.049, -0.019] | 0.852 | -0.014 | 256.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.891 | 0.890 | 0.883 | 0.874 | 0.862 | 0.841 | 0.832 | 0.814 | 0.802 | 0.789 | 0.763 |
| session_concentration | 0.891 | 0.877 | 0.868 | 0.858 | 0.840 | 0.829 | 0.817 | 0.812 | 0.794 | 0.783 | 0.763 |
