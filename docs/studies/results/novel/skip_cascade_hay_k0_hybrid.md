# Skipping the query encoder: bm25-hay_k0-seed0-warm vs hybrid-hay_k0-seed0-warm

Cheap plan `bm25-hay_k0-seed0-warm`, full plan `hybrid-hay_k0-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.974 | +0.000 [+0.000, +0.000] | 0.974 | +0.000 | 26.9 |
| always cheap | 100.0% | 0.840 | -0.134 [-0.195, -0.078] | 0.840 | -0.012 | 0.8 |
| oracle on turn_recall@20 | 76.6% | 0.974 | +0.000 [+0.000, +0.000] | 0.871 | +0.000 | 6.9 |
| bm25_margin >= 0.1 (AgentIR) | 61.0% | 0.905 | -0.069 [-0.123, -0.026] | 0.892 | -0.004 | 11.0 |
| bm25_margin >= 0.01372 (dev-tuned, loss <= 0.0) | 90.9% | 0.854 | -0.120 [-0.180, -0.066] | 0.852 | -0.012 | 3.2 |
| bm25_margin >= 0.01372 (dev-tuned, loss <= 0.01) | 90.9% | 0.854 | -0.120 [-0.180, -0.066] | 0.852 | -0.012 | 3.2 |
| bm25_margin >= 0.01372 (dev-tuned, loss <= 0.02) | 90.9% | 0.854 | -0.120 [-0.180, -0.066] | 0.852 | -0.012 | 3.2 |
| session_concentration >= 0.3333 (dev-tuned, loss <= 0.0) | 97.4% | 0.854 | -0.120 [-0.179, -0.066] | 0.844 | -0.012 | 1.5 |
| session_concentration >= 0.3333 (dev-tuned, loss <= 0.01) | 97.4% | 0.854 | -0.120 [-0.179, -0.066] | 0.844 | -0.012 | 1.5 |
| session_concentration >= 0.3333 (dev-tuned, loss <= 0.02) | 97.4% | 0.854 | -0.120 [-0.179, -0.066] | 0.844 | -0.012 | 1.5 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.974 | 0.968 | 0.968 | 0.968 | 0.942 | 0.922 | 0.905 | 0.894 | 0.866 | 0.854 | 0.840 |
| session_concentration | 0.974 | 0.974 | 0.974 | 0.974 | 0.968 | 0.944 | 0.931 | 0.911 | 0.894 | 0.882 | 0.840 |
