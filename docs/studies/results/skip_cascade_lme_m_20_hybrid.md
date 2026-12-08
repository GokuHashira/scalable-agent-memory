# Skipping the query encoder: bm25-lme_m_20-seed0-warm vs hybrid-lme_m_20-seed0-warm

Cheap plan `bm25-lme_m_20-seed0-warm`, full plan `hybrid-lme_m_20-seed0-warm`. Thresholds tuned on 4 dev questions, scored on 13 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.756 | +0.000 [+0.000, +0.000] | 0.756 | +0.000 | 49.8 |
| always cheap | 100.0% | 0.577 | -0.179 [-0.359, -0.038] | 0.577 | -0.026 | 20.0 |
| oracle on turn_recall@20 | 69.2% | 0.756 | +0.000 [+0.000, +0.000] | 0.632 | +0.077 | 29.2 |
| bm25_margin >= 0.1 (AgentIR) | 30.8% | 0.718 | -0.038 [-0.115, +0.000] | 0.701 | +0.000 | 40.8 |
| bm25_margin >= 0.06765 (dev-tuned, loss <= 0.0) | 53.8% | 0.718 | -0.038 [-0.115, +0.000] | 0.660 | +0.077 | 33.9 |
| bm25_margin >= 0.06765 (dev-tuned, loss <= 0.01) | 53.8% | 0.718 | -0.038 [-0.115, +0.000] | 0.660 | +0.077 | 33.9 |
| bm25_margin >= 0.06765 (dev-tuned, loss <= 0.02) | 53.8% | 0.718 | -0.038 [-0.115, +0.000] | 0.660 | +0.077 | 33.9 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.756 | +0.000 [+0.000, +0.000] | 0.756 | +0.000 | 49.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.756 | +0.000 [+0.000, +0.000] | 0.756 | +0.000 | 49.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.756 | +0.000 [+0.000, +0.000] | 0.756 | +0.000 | 49.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 8% | 23% | 31% | 38% | 46% | 62% | 69% | 77% | 92% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.756 | 0.756 | 0.756 | 0.718 | 0.718 | 0.718 | 0.718 | 0.679 | 0.679 | 0.654 | 0.577 |
| session_concentration | 0.756 | 0.756 | 0.718 | 0.718 | 0.679 | 0.679 | 0.603 | 0.603 | 0.577 | 0.577 | 0.577 |
