# Skipping the query encoder: bm25-hay_k0-seed0-warm vs dense-hay_k0-seed0-warm

Cheap plan `bm25-hay_k0-seed0-warm`, full plan `dense-hay_k0-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.984 | +0.000 [+0.000, +0.000] | 0.984 | +0.000 | 26.5 |
| always cheap | 100.0% | 0.840 | -0.144 [-0.211, -0.082] | 0.840 | -0.015 | 0.8 |
| oracle on turn_recall@20 | 74.0% | 0.991 | +0.006 [+0.000, +0.019] | 0.878 | +0.000 | 7.5 |
| bm25_margin >= 0.1 (AgentIR) | 61.0% | 0.915 | -0.069 [-0.126, -0.019] | 0.896 | -0.004 | 10.8 |
| bm25_margin >= 0.2532 (dev-tuned, loss <= 0.0) | 29.9% | 0.978 | -0.006 [-0.019, +0.000] | 0.941 | +0.000 | 18.8 |
| bm25_margin >= 0.2532 (dev-tuned, loss <= 0.01) | 29.9% | 0.978 | -0.006 [-0.019, +0.000] | 0.941 | +0.000 | 18.8 |
| bm25_margin >= 0.1006 (dev-tuned, loss <= 0.02) | 61.0% | 0.915 | -0.069 [-0.126, -0.019] | 0.896 | -0.004 | 10.8 |
| session_concentration >= 1 (dev-tuned, loss <= 0.0) | 39.0% | 0.978 | -0.006 [-0.019, +0.000] | 0.928 | +0.000 | 16.5 |
| session_concentration >= 1 (dev-tuned, loss <= 0.01) | 39.0% | 0.978 | -0.006 [-0.019, +0.000] | 0.928 | +0.000 | 16.5 |
| session_concentration >= 1 (dev-tuned, loss <= 0.02) | 39.0% | 0.978 | -0.006 [-0.019, +0.000] | 0.928 | +0.000 | 16.5 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.984 | 0.978 | 0.978 | 0.978 | 0.945 | 0.926 | 0.915 | 0.899 | 0.871 | 0.854 | 0.840 |
| session_concentration | 0.984 | 0.984 | 0.984 | 0.984 | 0.978 | 0.954 | 0.936 | 0.910 | 0.899 | 0.882 | 0.840 |
