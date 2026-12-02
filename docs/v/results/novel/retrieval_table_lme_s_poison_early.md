# Retrieval table (local evidence metrics)

Questions: `data/lme_s_poison_early/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_early-seed0-warm | 470 | 0.825 | 0.905 | 0.755 | 1842.5 | 1.9 | 3.3 |
| bounded-lme_s_poison_early-seed0-warm | 470 | 0.880 | 0.958 | 0.927 | 1718.3 | 31.2 | 33.8 |
| dense-lme_s_poison_early-seed0-warm | 470 | 0.875 | 0.985 | 0.940 | 1554.4 | 28.7 | 29.9 |
| hybrid-lme_s_poison_early-seed0-warm | 470 | 0.880 | 0.963 | 0.880 | 1806.6 | 30.5 | 32.7 |
| one_hop-lme_s_poison_early-seed0-warm | 470 | 0.880 | 0.946 | 0.921 | 1736.4 | 31.3 | 33.2 |
| summary_first-lme_s_poison_early-seed0-warm | 470 | 0.813 | 0.861 | 0.849 | 1724.0 | 29.2 | 30.3 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_early-seed0-warm | 0.979 | 0.840 | 1.000 | 0.800 | 0.984 | 0.870 |
| bounded-lme_s_poison_early-seed0-warm | 0.993 | 0.952 | 1.000 | 0.867 | 1.000 | 0.925 |
| dense-lme_s_poison_early-seed0-warm | 1.000 | 0.979 | 1.000 | 1.000 | 1.000 | 0.965 |
| hybrid-lme_s_poison_early-seed0-warm | 1.000 | 0.943 | 1.000 | 0.967 | 1.000 | 0.925 |
| one_hop-lme_s_poison_early-seed0-warm | 0.986 | 0.937 | 1.000 | 0.833 | 1.000 | 0.907 |
| summary_first-lme_s_poison_early-seed0-warm | 0.938 | 0.836 | 0.964 | 0.733 | 0.828 | 0.843 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_early-seed0-warm | 0.910 | 0.598 | 0.875 | 0.406 | 0.930 | 0.760 |
| bounded-lme_s_poison_early-seed0-warm | 0.986 | 0.896 | 1.000 | 0.806 | 0.992 | 0.888 |
| dense-lme_s_poison_early-seed0-warm | 0.986 | 0.922 | 0.982 | 0.906 | 0.977 | 0.901 |
| hybrid-lme_s_poison_early-seed0-warm | 0.975 | 0.800 | 0.964 | 0.733 | 0.977 | 0.850 |
| one_hop-lme_s_poison_early-seed0-warm | 0.975 | 0.881 | 1.000 | 0.806 | 0.992 | 0.884 |
| summary_first-lme_s_poison_early-seed0-warm | 0.924 | 0.818 | 0.964 | 0.722 | 0.828 | 0.825 |
