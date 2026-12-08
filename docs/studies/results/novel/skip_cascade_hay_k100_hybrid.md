# Skipping the query encoder: bm25-hay_k100-seed0-warm vs hybrid-hay_k100-seed0-warm

Cheap plan `bm25-hay_k100-seed0-warm`, full plan `hybrid-hay_k100-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.910 | +0.000 [+0.000, +0.000] | 0.910 | +0.000 | 33.2 |
| always cheap | 100.0% | 0.762 | -0.147 [-0.219, -0.083] | 0.762 | -0.111 | 3.7 |
| oracle on turn_recall@20 | 77.9% | 0.910 | +0.000 [+0.000, +0.000] | 0.795 | -0.026 | 10.3 |
| bm25_margin >= 0.1 (AgentIR) | 40.3% | 0.858 | -0.052 [-0.104, -0.013] | 0.850 | -0.032 | 21.3 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.0) | 23.4% | 0.897 | -0.013 [-0.039, +0.000] | 0.875 | +0.000 | 26.3 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.01) | 23.4% | 0.897 | -0.013 [-0.039, +0.000] | 0.875 | +0.000 | 26.3 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.02) | 23.4% | 0.897 | -0.013 [-0.039, +0.000] | 0.875 | +0.000 | 26.3 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.910 | +0.000 [+0.000, +0.000] | 0.910 | +0.000 | 33.2 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.910 | +0.000 [+0.000, +0.000] | 0.910 | +0.000 | 33.2 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.910 | +0.000 [+0.000, +0.000] | 0.910 | +0.000 | 33.2 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.910 | 0.910 | 0.897 | 0.897 | 0.858 | 0.845 | 0.824 | 0.791 | 0.778 | 0.778 | 0.762 |
| session_concentration | 0.910 | 0.890 | 0.871 | 0.871 | 0.858 | 0.853 | 0.827 | 0.811 | 0.804 | 0.772 | 0.762 |
