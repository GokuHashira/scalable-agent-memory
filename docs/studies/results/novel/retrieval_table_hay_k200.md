# Retrieval table (local evidence metrics)

Questions: `data/hay_k200/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_k200-seed0-warm | 97 | 0.829 | 0.875 | 0.755 | 1838.3 | 6.0 | 15.8 |
| bounded-hay_k200-seed0-warm | 97 | 0.898 | 0.952 | 0.920 | 1694.3 | 39.8 | 45.1 |
| dense-hay_k200-seed0-warm | 97 | 0.896 | 0.962 | 0.937 | 1458.8 | 31.2 | 33.2 |
| hybrid-hay_k200-seed0-warm | 97 | 0.898 | 0.960 | 0.907 | 1773.7 | 39.5 | 45.6 |
| one_hop-hay_k200-seed0-warm | 97 | 0.898 | 0.941 | 0.912 | 1687.1 | 40.0 | 45.9 |
| summary_first-hay_k200-seed0-warm | 97 | 0.809 | 0.832 | 0.828 | 1726.8 | 32.0 | 33.3 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k200-seed0-warm | 0.906 | 0.799 | 1.000 | 0.833 | 1.000 | 0.823 |
| bounded-hay_k200-seed0-warm | 1.000 | 0.948 | 1.000 | 1.000 | 1.000 | 0.872 |
| dense-hay_k200-seed0-warm | 1.000 | 0.944 | 1.000 | 1.000 | 1.000 | 0.914 |
| hybrid-hay_k200-seed0-warm | 1.000 | 0.931 | 1.000 | 1.000 | 1.000 | 0.919 |
| one_hop-hay_k200-seed0-warm | 1.000 | 0.927 | 1.000 | 1.000 | 1.000 | 0.854 |
| summary_first-hay_k200-seed0-warm | 0.938 | 0.812 | 1.000 | 0.500 | 0.923 | 0.749 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k200-seed0-warm | 0.844 | 0.667 | 1.000 | 0.417 | 0.923 | 0.677 |
| bounded-hay_k200-seed0-warm | 1.000 | 0.903 | 1.000 | 0.833 | 1.000 | 0.836 |
| dense-hay_k200-seed0-warm | 0.969 | 0.920 | 1.000 | 1.000 | 1.000 | 0.862 |
| hybrid-hay_k200-seed0-warm | 1.000 | 0.875 | 1.000 | 0.917 | 0.923 | 0.832 |
| one_hop-hay_k200-seed0-warm | 1.000 | 0.889 | 1.000 | 0.833 | 1.000 | 0.821 |
| summary_first-hay_k200-seed0-warm | 0.906 | 0.819 | 1.000 | 0.500 | 0.923 | 0.747 |
