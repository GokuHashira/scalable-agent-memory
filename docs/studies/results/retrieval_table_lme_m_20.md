# Retrieval table (local evidence metrics)

Questions: `data/lme_m_20/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-lme_m_20-seed0-warm | 17 | 0.735 | 0.824 | 0.657 | 1775.5 | 17.2 | 29.0 |
| bounded-lme_m_20-seed0-warm | 17 | 0.735 | 0.853 | 0.716 | 1652.7 | 48.1 | 60.0 |
| dense-lme_m_20-seed0-warm | 17 | 0.725 | 0.902 | 0.814 | 1394.5 | 29.2 | 31.2 |
| hybrid-lme_m_20-seed0-warm | 17 | 0.735 | 0.843 | 0.814 | 1786.8 | 48.4 | 60.1 |
| one_hop-lme_m_20-seed0-warm | 17 | 0.735 | 0.853 | 0.745 | 1638.7 | 47.6 | 62.8 |
| summary_first-lme_m_20-seed0-warm | 17 | 0.588 | 0.676 | 0.598 | 1644.2 | 31.0 | 34.2 |


## Per question type: session recall@20

| run (session_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 | 0.600 |
| bounded-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 |
| dense-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 |
| hybrid-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 0.667 |
| one_hop-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.500 |
| summary_first-lme_m_20-seed0-warm | 1.000 | 0.833 | 1.000 | 0.000 | 0.667 | 0.400 |


## Per question type: turn recall@20

| run (turn_recall@20) | knowledge-update | multi-session | single-session-assistant | single-session-preference | single-session-user | temporal-reasoning |
|---|---|---|---|---|---|---|
| bm25-lme_m_20-seed0-warm | 1.000 | 0.833 | 1.000 | 0.000 | 0.667 | 0.333 |
| bounded-lme_m_20-seed0-warm | 1.000 | 0.833 | 1.000 | 0.000 | 0.667 | 0.533 |
| dense-lme_m_20-seed0-warm | 1.000 | 0.833 | 1.000 | 1.000 | 0.667 | 0.667 |
| hybrid-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 1.000 | 0.667 | 0.567 |
| one_hop-lme_m_20-seed0-warm | 1.000 | 1.000 | 1.000 | 0.000 | 0.667 | 0.533 |
| summary_first-lme_m_20-seed0-warm | 1.000 | 0.667 | 1.000 | 0.000 | 0.333 | 0.433 |
