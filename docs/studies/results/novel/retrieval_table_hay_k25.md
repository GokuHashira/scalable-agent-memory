# Retrieval table (local evidence metrics)

Questions: `data/hay_k25/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_k25-seed0-warm | 97 | 0.882 | 0.937 | 0.837 | 1816.7 | 1.4 | 2.6 |
| bounded-hay_k25-seed0-warm | 97 | 0.958 | 0.980 | 0.972 | 1771.7 | 29.1 | 30.7 |
| dense-hay_k25-seed0-warm | 97 | 0.955 | 0.995 | 0.982 | 1603.3 | 27.8 | 28.5 |
| hybrid-hay_k25-seed0-warm | 97 | 0.958 | 0.993 | 0.944 | 1809.2 | 28.8 | 30.2 |
| one_hop-hay_k25-seed0-warm | 97 | 0.958 | 0.975 | 0.972 | 1723.0 | 29.2 | 30.8 |
| summary_first-hay_k25-seed0-warm | 97 | 0.926 | 0.944 | 0.934 | 1764.6 | 28.3 | 29.2 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k25-seed0-warm | 0.969 | 0.878 | 1.000 | 1.000 | 1.000 | 0.900 |
| bounded-hay_k25-seed0-warm | 1.000 | 0.969 | 1.000 | 1.000 | 1.000 | 0.956 |
| dense-hay_k25-seed0-warm | 1.000 | 0.979 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid-hay_k25-seed0-warm | 1.000 | 0.979 | 1.000 | 1.000 | 1.000 | 0.993 |
| one_hop-hay_k25-seed0-warm | 1.000 | 0.969 | 1.000 | 1.000 | 1.000 | 0.937 |
| summary_first-hay_k25-seed0-warm | 0.969 | 0.931 | 1.000 | 0.833 | 0.923 | 0.954 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k25-seed0-warm | 0.906 | 0.753 | 1.000 | 0.917 | 0.923 | 0.744 |
| bounded-hay_k25-seed0-warm | 1.000 | 0.965 | 1.000 | 1.000 | 1.000 | 0.930 |
| dense-hay_k25-seed0-warm | 0.969 | 0.979 | 1.000 | 1.000 | 1.000 | 0.974 |
| hybrid-hay_k25-seed0-warm | 1.000 | 0.896 | 1.000 | 1.000 | 1.000 | 0.893 |
| one_hop-hay_k25-seed0-warm | 1.000 | 0.965 | 1.000 | 1.000 | 1.000 | 0.930 |
| summary_first-hay_k25-seed0-warm | 0.938 | 0.938 | 1.000 | 0.833 | 0.923 | 0.930 |
