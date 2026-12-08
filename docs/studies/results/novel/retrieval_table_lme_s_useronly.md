# Retrieval table (local evidence metrics)

Questions: `data/lme_s_useronly/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_s_useronly-seed0-warm | 470 | 0.840 | 0.939 | 0.864 | 1189.7 | 1.0 | 1.8 |
| bounded-lme_s_useronly-seed0-warm | 470 | 0.908 | 0.968 | 0.953 | 965.8 | 27.3 | 28.6 |
| dense-lme_s_useronly-seed0-warm | 470 | 0.915 | 0.990 | 0.966 | 925.4 | 26.3 | 27.2 |
| hybrid-lme_s_useronly-seed0-warm | 470 | 0.908 | 0.987 | 0.949 | 1096.1 | 27.1 | 28.6 |
| one_hop-lme_s_useronly-seed0-warm | 470 | 0.908 | 0.962 | 0.940 | 922.7 | 27.3 | 28.6 |
| summary_first-lme_s_useronly-seed0-warm | 470 | 0.861 | 0.894 | 0.890 | 1100.4 | 26.9 | 27.9 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_useronly-seed0-warm | 1.000 | 0.924 | 0.893 | 0.867 | 1.000 | 0.925 |
| bounded-lme_s_useronly-seed0-warm | 1.000 | 0.973 | 0.964 | 0.867 | 1.000 | 0.956 |
| dense-lme_s_useronly-seed0-warm | 1.000 | 0.983 | 1.000 | 1.000 | 1.000 | 0.980 |
| hybrid-lme_s_useronly-seed0-warm | 1.000 | 0.974 | 0.982 | 1.000 | 1.000 | 0.984 |
| one_hop-lme_s_useronly-seed0-warm | 1.000 | 0.967 | 0.964 | 0.833 | 1.000 | 0.947 |
| summary_first-lme_s_useronly-seed0-warm | 0.965 | 0.915 | 0.893 | 0.700 | 0.859 | 0.899 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_useronly-seed0-warm | 0.981 | 0.808 | 0.800 | 0.622 | 0.984 | 0.850 |
| bounded-lme_s_useronly-seed0-warm | 1.000 | 0.955 | 1.000 | 0.822 | 1.000 | 0.930 |
| dense-lme_s_useronly-seed0-warm | 1.000 | 0.955 | 1.000 | 0.906 | 0.984 | 0.961 |
| hybrid-lme_s_useronly-seed0-warm | 1.000 | 0.910 | 1.000 | 0.872 | 1.000 | 0.949 |
| one_hop-lme_s_useronly-seed0-warm | 1.000 | 0.920 | 1.000 | 0.789 | 1.000 | 0.927 |
| summary_first-lme_s_useronly-seed0-warm | 0.965 | 0.907 | 1.000 | 0.689 | 0.859 | 0.889 |
