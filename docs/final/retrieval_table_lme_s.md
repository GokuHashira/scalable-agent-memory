# Retrieval table (local evidence metrics)

Questions: `data/lme_s/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_s-seed0-warm | 470 | 0.838 | 0.904 | 0.752 | 1843.0 | 1.8 | 2.9 |
| bounded-lme_s-seed0-warm | 470 | 0.894 | 0.947 | 0.925 | 1752.6 | 19.1 | 20.7 |
| dense-lme_s-seed0-warm | 470 | 0.905 | 0.988 | 0.947 | 1567.6 | 17.2 | 69.4 |
| hybrid-lme_s-seed0-warm | 470 | 0.894 | 0.965 | 0.885 | 1810.3 | 18.9 | 20.8 |
| one_hop-lme_s-seed0-warm | 470 | 0.894 | 0.935 | 0.913 | 1751.8 | 19.0 | 20.6 |
| summary_first-lme_s-seed0-warm | 470 | 0.842 | 0.880 | 0.863 | 1729.8 | 17.9 | 20.2 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s-seed0-warm | 0.979 | 0.837 | 1.000 | 0.800 | 0.984 | 0.868 |
| bounded-lme_s-seed0-warm | 0.993 | 0.943 | 1.000 | 0.800 | 1.000 | 0.910 |
| dense-lme_s-seed0-warm | 1.000 | 0.981 | 1.000 | 1.000 | 1.000 | 0.973 |
| hybrid-lme_s-seed0-warm | 1.000 | 0.950 | 1.000 | 0.967 | 1.000 | 0.928 |
| one_hop-lme_s-seed0-warm | 0.986 | 0.918 | 1.000 | 0.767 | 1.000 | 0.902 |
| summary_first-lme_s-seed0-warm | 0.951 | 0.874 | 0.964 | 0.733 | 0.859 | 0.852 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s-seed0-warm | 0.910 | 0.601 | 0.875 | 0.372 | 0.930 | 0.754 |
| bounded-lme_s-seed0-warm | 0.986 | 0.892 | 1.000 | 0.756 | 0.992 | 0.895 |
| dense-lme_s-seed0-warm | 0.986 | 0.926 | 0.982 | 0.906 | 0.977 | 0.924 |
| hybrid-lme_s-seed0-warm | 0.975 | 0.811 | 0.982 | 0.733 | 0.977 | 0.852 |
| one_hop-lme_s-seed0-warm | 0.975 | 0.874 | 1.000 | 0.756 | 0.992 | 0.875 |
| summary_first-lme_s-seed0-warm | 0.938 | 0.842 | 0.964 | 0.722 | 0.859 | 0.831 |
