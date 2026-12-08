# Skipping the query encoder: bm25-hay_kall-seed0-warm vs hybrid-hay_kall-seed0-warm

Cheap plan `bm25-hay_kall-seed0-warm`, full plan `hybrid-hay_kall-seed0-warm`. Thresholds tuned on 20 dev questions, scored on 77 test questions with gold evidence. Δ is the paired difference against always running the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping the same share of queries at random.

| policy | encodings skipped | turn_recall@20 | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |
|---|---|---|---|---|---|---|
| always full | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| always cheap | 100.0% | 0.708 | -0.145 [-0.215, -0.080] | 0.708 | -0.101 | 17.6 |
| oracle on turn_recall@20 | 76.6% | 0.857 | +0.004 [+0.000, +0.013] | 0.741 | -0.032 | 26.0 |
| bm25_margin >= 0.1 (AgentIR) | 33.8% | 0.833 | -0.019 [-0.052, +0.000] | 0.803 | -0.006 | 40.8 |
| bm25_margin >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| bm25_margin >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| bm25_margin >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| session_concentration >= inf (dev-tuned, loss <= 0.0) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| session_concentration >= inf (dev-tuned, loss <= 0.01) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |
| session_concentration >= inf (dev-tuned, loss <= 0.02) | 0.0% | 0.852 | +0.000 [+0.000, +0.000] | 0.852 | +0.000 | 52.5 |

## turn_recall@20 when the most confident share of queries skips the encoder (test)

| signal | 0% | 10% | 19% | 30% | 40% | 49% | 60% | 70% | 81% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25_margin | 0.852 | 0.852 | 0.852 | 0.833 | 0.813 | 0.794 | 0.768 | 0.754 | 0.754 | 0.734 | 0.708 |
| session_concentration | 0.852 | 0.852 | 0.839 | 0.839 | 0.833 | 0.833 | 0.807 | 0.769 | 0.752 | 0.732 | 0.708 |
