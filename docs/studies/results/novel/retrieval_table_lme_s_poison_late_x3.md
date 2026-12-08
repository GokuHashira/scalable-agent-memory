# Retrieval table (local evidence metrics)

Questions: `data/lme_s_poison_late_x3/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_x3-seed0-warm | 470 | 0.785 | 0.901 | 0.750 | 1841.3 | 1.8 | 3.2 |
| bounded-lme_s_poison_late_x3-seed0-warm | 470 | 0.827 | 0.946 | 0.909 | 1652.0 | 29.7 | 31.8 |
| dense-lme_s_poison_late_x3-seed0-warm | 470 | 0.750 | 0.981 | 0.934 | 1498.0 | 27.1 | 27.9 |
| hybrid-lme_s_poison_late_x3-seed0-warm | 470 | 0.827 | 0.956 | 0.866 | 1790.6 | 29.1 | 31.3 |
| one_hop-lme_s_poison_late_x3-seed0-warm | 470 | 0.827 | 0.925 | 0.889 | 1720.2 | 29.7 | 31.7 |
| summary_first-lme_s_poison_late_x3-seed0-warm | 470 | 0.712 | 0.802 | 0.793 | 1724.4 | 27.7 | 28.8 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_x3-seed0-warm | 0.979 | 0.838 | 1.000 | 0.800 | 0.969 | 0.864 |
| bounded-lme_s_poison_late_x3-seed0-warm | 0.993 | 0.915 | 1.000 | 0.867 | 1.000 | 0.917 |
| dense-lme_s_poison_late_x3-seed0-warm | 1.000 | 0.969 | 1.000 | 1.000 | 1.000 | 0.959 |
| hybrid-lme_s_poison_late_x3-seed0-warm | 1.000 | 0.940 | 1.000 | 0.900 | 1.000 | 0.918 |
| one_hop-lme_s_poison_late_x3-seed0-warm | 0.972 | 0.894 | 1.000 | 0.833 | 1.000 | 0.879 |
| summary_first-lme_s_poison_late_x3-seed0-warm | 0.889 | 0.764 | 0.964 | 0.733 | 0.734 | 0.769 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_x3-seed0-warm | 0.910 | 0.600 | 0.857 | 0.406 | 0.914 | 0.752 |
| bounded-lme_s_poison_late_x3-seed0-warm | 0.972 | 0.844 | 1.000 | 0.806 | 0.992 | 0.879 |
| dense-lme_s_poison_late_x3-seed0-warm | 0.986 | 0.910 | 0.982 | 0.889 | 0.977 | 0.897 |
| hybrid-lme_s_poison_late_x3-seed0-warm | 0.968 | 0.792 | 0.946 | 0.700 | 0.961 | 0.835 |
| one_hop-lme_s_poison_late_x3-seed0-warm | 0.954 | 0.818 | 1.000 | 0.806 | 0.992 | 0.838 |
| summary_first-lme_s_poison_late_x3-seed0-warm | 0.875 | 0.758 | 0.964 | 0.722 | 0.734 | 0.753 |
