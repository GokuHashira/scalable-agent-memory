# Skipping the query encoder: bm25-hay_k100-seed0-warm vs dense-hay_k100-seed0-warm

Cheap plan `bm25-hay_k100-seed0-warm`, full plan `dense-hay_k100-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.936 | +0.000 [+0.000, +0.000] | 0.936 | +0.000 | 28.8 |
| always cheap | 100.0% | 0.762 | -0.174 [-0.260, -0.095] | 0.762 | -0.105 | 3.7 |
| oracle on turn_recall@20 | 74.0% | 0.952 | +0.015 [+0.000, +0.035] | 0.807 | -0.015 | 10.4 |
| bm25_margin >= 0.1 (AgentIR) | 40.3% | 0.884 | -0.052 [-0.104, -0.013] | 0.866 | -0.032 | 19.0 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.0) | 23.4% | 0.923 | -0.013 [-0.039, +0.000] | 0.896 | +0.000 | 23.2 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.01) | 23.4% | 0.923 | -0.013 [-0.039, +0.000] | 0.896 | +0.000 | 23.2 |
| bm25_margin >= 0.2149 (dev-tuned, loss <= 0.02) | 23.4% | 0.923 | -0.013 [-0.039, +0.000] | 0.896 | +0.000 | 23.2 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.936 | +0.000 [+0.000, +0.000] | 0.936 | +0.000 | 28.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.936 | +0.000 [+0.000, +0.000] | 0.936 | +0.000 | 28.8 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.936 | +0.000 [+0.000, +0.000] | 0.936 | +0.000 | 28.8 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.936 | 0.936 | 0.923 | 0.923 | 0.884 | 0.871 | 0.843 | 0.804 | 0.796 | 0.785 | 0.762 |
| session_concentration | 0.936 | 0.910 | 0.897 | 0.897 | 0.884 | 0.876 | 0.863 | 0.832 | 0.830 | 0.791 | 0.762 |
