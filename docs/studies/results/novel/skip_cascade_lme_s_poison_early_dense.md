# Skipping the query encoder: bm25-lme_s_poison_early-seed0-warm vs dense-lme_s_poison_early-seed0-warm

Cheap plan `bm25-lme_s_poison_early-seed0-warm`, full plan `dense-lme_s_poison_early-seed0-warm`. Thresholds tuned on 94 dev questions, scored on 376 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.943 | +0.000 [+0.000, +0.000] | 0.943 | +0.000 | 28.7 |
| always cheap | 100.0% | 0.749 | -0.194 [-0.231, -0.157] | 0.749 | -0.079 | 2.1 |
| oracle on turn_recall@20 | 71.3% | 0.953 | +0.010 [+0.003, +0.019] | 0.805 | -0.005 | 9.7 |
| bm25_margin >= 0.1 (AgentIR) | 55.3% | 0.838 | -0.105 [-0.134, -0.078] | 0.836 | -0.034 | 14.0 |
| bm25_margin >= 0.3824 (dev-tuned, loss <= 0.0) | 9.8% | 0.927 | -0.016 [-0.029, -0.006] | 0.924 | -0.009 | 26.1 |
| bm25_margin >= 0.3824 (dev-tuned, loss <= 0.01) | 9.8% | 0.927 | -0.016 [-0.029, -0.006] | 0.924 | -0.009 | 26.1 |
| bm25_margin >= 0.2016 (dev-tuned, loss <= 0.02) | 30.6% | 0.894 | -0.049 [-0.070, -0.030] | 0.884 | -0.016 | 20.5 |
| session_concentration >= 0.9 (dev-tuned, loss <= 0.0) | 1.3% | 0.940 | -0.003 [-0.008, +0.000] | 0.940 | -0.001 | 28.3 |
| session_concentration >= 0.7778 (dev-tuned, loss <= 0.01) | 8.0% | 0.930 | -0.013 [-0.027, -0.001] | 0.927 | -0.004 | 26.6 |
| session_concentration >= 0.625 (dev-tuned, loss <= 0.02) | 16.8% | 0.915 | -0.028 [-0.045, -0.012] | 0.910 | -0.008 | 24.2 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 20% | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.943 | 0.927 | 0.907 | 0.895 | 0.881 | 0.850 | 0.829 | 0.810 | 0.786 | 0.771 | 0.749 |
| session_concentration | 0.943 | 0.926 | 0.906 | 0.884 | 0.870 | 0.849 | 0.837 | 0.818 | 0.809 | 0.783 | 0.749 |
