# Retrieval table (local evidence metrics)

Questions: `data/hay_k0/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_k0-seed0-warm | 97 | 0.960 | 0.978 | 0.845 | 1761.8 | 0.8 | 1.0 |
| bounded-hay_k0-seed0-warm | 97 | 0.979 | 1.000 | 0.993 | 1708.7 | 26.9 | 27.8 |
| dense-hay_k0-seed0-warm | 97 | 0.976 | 1.000 | 0.988 | 1700.5 | 26.5 | 27.1 |
| hybrid-hay_k0-seed0-warm | 97 | 0.979 | 0.998 | 0.961 | 1748.0 | 27.0 | 27.8 |
| one_hop-hay_k0-seed0-warm | 97 | 0.979 | 0.995 | 0.987 | 1707.2 | 27.0 | 28.2 |
| summary_first-hay_k0-seed0-warm | 97 | 0.976 | 1.000 | 0.988 | 1700.5 | 26.9 | 27.6 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k0-seed0-warm | 1.000 | 0.972 | 0.909 | 1.000 | 1.000 | 0.983 |
| bounded-hay_k0-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| dense-hay_k0-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| hybrid-hay_k0-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.993 |
| one_hop-hay_k0-seed0-warm | 1.000 | 0.990 | 1.000 | 1.000 | 1.000 | 0.993 |
| summary_first-hay_k0-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_k0-seed0-warm | 0.875 | 0.722 | 0.909 | 0.917 | 1.000 | 0.819 |
| bounded-hay_k0-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 |
| dense-hay_k0-seed0-warm | 0.969 | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 |
| hybrid-hay_k0-seed0-warm | 1.000 | 0.948 | 1.000 | 1.000 | 1.000 | 0.907 |
| one_hop-hay_k0-seed0-warm | 1.000 | 0.986 | 1.000 | 1.000 | 1.000 | 0.967 |
| summary_first-hay_k0-seed0-warm | 0.969 | 1.000 | 1.000 | 1.000 | 1.000 | 0.974 |
