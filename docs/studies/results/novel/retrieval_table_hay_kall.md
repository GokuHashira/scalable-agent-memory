# Retrieval table (local evidence metrics)

Questions: `data/hay_kall/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-hay_kall-seed0-warm | 97 | 0.789 | 0.847 | 0.727 | 1815.7 | 15.9 | 34.4 |
| bounded-hay_kall-seed0-warm | 97 | 0.871 | 0.935 | 0.901 | 1693.3 | 50.5 | 66.8 |
| dense-hay_kall-seed0-warm | 97 | 0.821 | 0.949 | 0.884 | 1449.0 | 31.9 | 33.8 |
| hybrid-hay_kall-seed0-warm | 97 | 0.871 | 0.940 | 0.867 | 1794.2 | 51.5 | 68.3 |
| one_hop-hay_kall-seed0-warm | 97 | 0.871 | 0.925 | 0.896 | 1705.8 | 50.5 | 70.5 |
| summary_first-hay_kall-seed0-warm | 97 | 0.766 | 0.793 | 0.791 | 1712.6 | 33.5 | 35.0 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_kall-seed0-warm | 0.906 | 0.726 | 1.000 | 0.833 | 1.000 | 0.786 |
| bounded-hay_kall-seed0-warm | 1.000 | 0.903 | 1.000 | 1.000 | 1.000 | 0.854 |
| dense-hay_kall-seed0-warm | 1.000 | 0.913 | 1.000 | 1.000 | 1.000 | 0.895 |
| hybrid-hay_kall-seed0-warm | 1.000 | 0.868 | 1.000 | 1.000 | 1.000 | 0.900 |
| one_hop-hay_kall-seed0-warm | 1.000 | 0.882 | 1.000 | 1.000 | 1.000 | 0.835 |
| summary_first-hay_kall-seed0-warm | 0.906 | 0.740 | 1.000 | 0.500 | 0.923 | 0.693 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-hay_kall-seed0-warm | 0.844 | 0.580 | 1.000 | 0.417 | 0.923 | 0.651 |
| bounded-hay_kall-seed0-warm | 1.000 | 0.844 | 1.000 | 0.833 | 1.000 | 0.821 |
| dense-hay_kall-seed0-warm | 0.969 | 0.847 | 0.909 | 0.917 | 0.923 | 0.828 |
| hybrid-hay_kall-seed0-warm | 1.000 | 0.771 | 1.000 | 0.917 | 0.923 | 0.783 |
| one_hop-hay_kall-seed0-warm | 1.000 | 0.823 | 1.000 | 0.833 | 1.000 | 0.821 |
| summary_first-hay_kall-seed0-warm | 0.875 | 0.747 | 1.000 | 0.500 | 0.923 | 0.698 |
