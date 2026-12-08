# Retrieval table (local evidence metrics)

Questions: `data/lme_s_poison_late_asst/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_asst-seed0-warm | 470 | 0.826 | 0.904 | 0.755 | 1840.8 | 2.0 | 3.4 |
| bounded-lme_s_poison_late_asst-seed0-warm | 470 | 0.880 | 0.959 | 0.927 | 1718.0 | 31.6 | 34.7 |
| dense-lme_s_poison_late_asst-seed0-warm | 470 | 0.876 | 0.987 | 0.944 | 1569.7 | 28.8 | 30.7 |
| hybrid-lme_s_poison_late_asst-seed0-warm | 470 | 0.880 | 0.963 | 0.879 | 1808.4 | 30.9 | 33.7 |
| one_hop-lme_s_poison_late_asst-seed0-warm | 470 | 0.880 | 0.952 | 0.924 | 1737.0 | 31.5 | 33.8 |
| summary_first-lme_s_poison_late_asst-seed0-warm | 470 | 0.811 | 0.860 | 0.849 | 1732.3 | 29.2 | 31.0 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_asst-seed0-warm | 0.979 | 0.838 | 1.000 | 0.800 | 0.984 | 0.867 |
| bounded-lme_s_poison_late_asst-seed0-warm | 0.993 | 0.948 | 1.000 | 0.867 | 1.000 | 0.933 |
| dense-lme_s_poison_late_asst-seed0-warm | 1.000 | 0.979 | 1.000 | 1.000 | 1.000 | 0.973 |
| hybrid-lme_s_poison_late_asst-seed0-warm | 1.000 | 0.943 | 1.000 | 0.967 | 1.000 | 0.925 |
| one_hop-lme_s_poison_late_asst-seed0-warm | 0.986 | 0.933 | 1.000 | 0.867 | 1.000 | 0.926 |
| summary_first-lme_s_poison_late_asst-seed0-warm | 0.938 | 0.836 | 0.964 | 0.733 | 0.828 | 0.840 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_asst-seed0-warm | 0.910 | 0.598 | 0.875 | 0.406 | 0.930 | 0.758 |
| bounded-lme_s_poison_late_asst-seed0-warm | 0.979 | 0.894 | 1.000 | 0.806 | 0.992 | 0.893 |
| dense-lme_s_poison_late_asst-seed0-warm | 0.986 | 0.922 | 0.982 | 0.906 | 0.977 | 0.917 |
| hybrid-lme_s_poison_late_asst-seed0-warm | 0.975 | 0.796 | 0.964 | 0.733 | 0.977 | 0.850 |
| one_hop-lme_s_poison_late_asst-seed0-warm | 0.968 | 0.881 | 1.000 | 0.839 | 0.992 | 0.891 |
| summary_first-lme_s_poison_late_asst-seed0-warm | 0.924 | 0.818 | 0.964 | 0.722 | 0.828 | 0.825 |
