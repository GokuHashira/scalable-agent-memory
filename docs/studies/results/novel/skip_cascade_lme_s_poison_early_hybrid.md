# Skipping the query encoder: bm25-lme_s_poison_early-seed0-warm vs hybrid-lme_s_poison_early-seed0-warm

Cheap plan `bm25-lme_s_poison_early-seed0-warm`, full plan `hybrid-lme_s_poison_early-seed0-warm`. Thresholds tuned on 94 dev questions, scored on 376 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.878 | +0.000 [+0.000, +0.000] | 0.878 | +0.000 | 30.7 |
| always cheap | 100.0% | 0.749 | -0.129 [-0.159, -0.101] | 0.749 | -0.056 | 2.1 |
| oracle on turn_recall@20 | 78.5% | 0.881 | +0.003 [+0.000, +0.007] | 0.777 | -0.009 | 8.2 |
| bm25_margin >= 0.1 (AgentIR) | 55.3% | 0.805 | -0.073 [-0.096, -0.051] | 0.807 | -0.026 | 14.8 |
| bm25_margin >= 0.2641 (dev-tuned, loss <= 0.0) | 19.7% | 0.857 | -0.022 [-0.035, -0.010] | 0.853 | -0.011 | 25.0 |
| bm25_margin >= 0.2258 (dev-tuned, loss <= 0.01) | 26.6% | 0.850 | -0.028 [-0.044, -0.015] | 0.844 | -0.012 | 23.0 |
| bm25_margin >= 0.2017 (dev-tuned, loss <= 0.02) | 30.6% | 0.849 | -0.030 [-0.045, -0.016] | 0.839 | -0.013 | 21.9 |
| session_concentration >= 0.9 (dev-tuned, loss <= 0.0) | 1.3% | 0.876 | -0.003 [-0.008, +0.000] | 0.877 | -0.001 | 30.3 |
| session_concentration >= 0.6667 (dev-tuned, loss <= 0.01) | 15.4% | 0.861 | -0.018 [-0.030, -0.008] | 0.858 | -0.003 | 26.2 |
| session_concentration >= 0.5714 (dev-tuned, loss <= 0.02) | 23.4% | 0.852 | -0.026 [-0.041, -0.014] | 0.848 | -0.008 | 24.0 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.878 | 0.869 | 0.857 | 0.849 | 0.838 | 0.816 | 0.800 | 0.788 | 0.771 | 0.767 | 0.749 |
| session_concentration | 0.878 | 0.863 | 0.855 | 0.837 | 0.828 | 0.817 | 0.810 | 0.798 | 0.788 | 0.769 | 0.749 |
