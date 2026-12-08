# Retrieval table (local evidence metrics)

Questions: `data/hay_k50/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_k50-seed0-warm | 97 | 0.866 | 0.906 | 0.801 | 1823.4 | 2.0 | 4.5 |
| bounded-hay_k50-seed0-warm | 97 | 0.942 | 0.977 | 0.970 | 1740.7 | 29.5 | 31.4 |
| dense-hay_k50-seed0-warm | 97 | 0.950 | 0.986 | 0.977 | 1521.5 | 26.9 | 27.4 |
| hybrid-hay_k50-seed0-warm | 97 | 0.942 | 0.977 | 0.942 | 1788.2 | 28.7 | 31.4 |
| one_hop-hay_k50-seed0-warm | 97 | 0.942 | 0.972 | 0.956 | 1722.2 | 29.6 | 31.5 |
| summary_first-hay_k50-seed0-warm | 97 | 0.918 | 0.930 | 0.923 | 1747.3 | 27.5 | 28.3 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k50-seed0-warm | 0.906 | 0.858 | 1.000 | 0.833 | 1.000 | 0.880 |
| bounded-hay_k50-seed0-warm | 1.000 | 0.969 | 1.000 | 1.000 | 1.000 | 0.946 |
| dense-hay_k50-seed0-warm | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | 0.988 |
| hybrid-hay_k50-seed0-warm | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | 0.956 |
| one_hop-hay_k50-seed0-warm | 1.000 | 0.969 | 1.000 | 1.000 | 1.000 | 0.928 |
| summary_first-hay_k50-seed0-warm | 0.969 | 0.896 | 1.000 | 0.833 | 0.923 | 0.934 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k50-seed0-warm | 0.844 | 0.733 | 1.000 | 0.667 | 0.923 | 0.726 |
| bounded-hay_k50-seed0-warm | 1.000 | 0.965 | 1.000 | 1.000 | 1.000 | 0.922 |
| dense-hay_k50-seed0-warm | 0.969 | 0.965 | 1.000 | 1.000 | 1.000 | 0.967 |
| hybrid-hay_k50-seed0-warm | 1.000 | 0.889 | 1.000 | 1.000 | 1.000 | 0.889 |
| one_hop-hay_k50-seed0-warm | 1.000 | 0.951 | 1.000 | 1.000 | 1.000 | 0.885 |
| summary_first-hay_k50-seed0-warm | 0.938 | 0.903 | 1.000 | 0.833 | 0.923 | 0.922 |
