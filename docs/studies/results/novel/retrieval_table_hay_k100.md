# Retrieval table (local evidence metrics)

Questions: `data/hay_k100/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_k100-seed0-warm | 97 | 0.830 | 0.887 | 0.780 | 1837.8 | 3.3 | 7.7 |
| bounded-hay_k100-seed0-warm | 97 | 0.937 | 0.974 | 0.942 | 1732.1 | 33.7 | 36.2 |
| dense-hay_k100-seed0-warm | 97 | 0.917 | 0.973 | 0.947 | 1512.6 | 28.8 | 29.5 |
| hybrid-hay_k100-seed0-warm | 97 | 0.937 | 0.977 | 0.923 | 1791.1 | 32.8 | 36.7 |
| one_hop-hay_k100-seed0-warm | 97 | 0.937 | 0.956 | 0.937 | 1720.1 | 33.5 | 36.3 |
| summary_first-hay_k100-seed0-warm | 97 | 0.882 | 0.892 | 0.888 | 1711.9 | 29.6 | 30.3 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k100-seed0-warm | 0.938 | 0.844 | 1.000 | 0.833 | 1.000 | 0.806 |
| bounded-hay_k100-seed0-warm | 1.000 | 0.955 | 1.000 | 1.000 | 1.000 | 0.946 |
| dense-hay_k100-seed0-warm | 1.000 | 0.944 | 1.000 | 1.000 | 1.000 | 0.951 |
| hybrid-hay_k100-seed0-warm | 1.000 | 0.958 | 1.000 | 1.000 | 1.000 | 0.956 |
| one_hop-hay_k100-seed0-warm | 1.000 | 0.934 | 1.000 | 1.000 | 1.000 | 0.900 |
| summary_first-hay_k100-seed0-warm | 0.938 | 0.868 | 1.000 | 0.833 | 0.923 | 0.841 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k100-seed0-warm | 0.844 | 0.733 | 1.000 | 0.583 | 0.923 | 0.670 |
| bounded-hay_k100-seed0-warm | 1.000 | 0.931 | 1.000 | 1.000 | 1.000 | 0.854 |
| dense-hay_k100-seed0-warm | 0.969 | 0.941 | 1.000 | 1.000 | 1.000 | 0.880 |
| hybrid-hay_k100-seed0-warm | 1.000 | 0.910 | 1.000 | 1.000 | 1.000 | 0.804 |
| one_hop-hay_k100-seed0-warm | 1.000 | 0.917 | 1.000 | 1.000 | 1.000 | 0.847 |
| summary_first-hay_k100-seed0-warm | 0.906 | 0.875 | 1.000 | 0.833 | 0.923 | 0.840 |
