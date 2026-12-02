# Skipping the query encoder: bm25-hay_kall-seed0-warm vs dense-hay_kall-seed0-warm

Cheap plan `bm25-hay_kall-seed0-warm`, full plan `dense-hay_kall-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| always cheap | 100.0% | 0.708 | -0.152 [-0.251, -0.055] | 0.708 | -0.116 | 17.6 |
| oracle on turn_recall@20 | 71.4% | 0.912 | +0.052 [+0.013, +0.104] | 0.751 | +0.000 | 22.4 |
| bm25_margin >= 0.1 (AgentIR) | 33.8% | 0.860 | +0.000 [-0.039, +0.039] | 0.808 | -0.006 | 28.1 |
| bm25_margin >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| bm25_margin >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| bm25_margin >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.860 | +0.000 [+0.000, +0.000] | 0.860 | +0.000 | 31.7 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.860 | 0.873 | 0.873 | 0.860 | 0.866 | 0.847 | 0.821 | 0.789 | 0.787 | 0.767 | 0.708 |
| session_concentration | 0.860 | 0.847 | 0.840 | 0.840 | 0.834 | 0.840 | 0.827 | 0.791 | 0.763 | 0.743 | 0.708 |
