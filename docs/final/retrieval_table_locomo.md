# Retrieval table (local evidence metrics)

Questions: `data/locomo/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-locomo-seed0-warm | 1540 | 0.729 | 0.902 | 0.560 | 656.0 | 0.9 | 1.3 |
| bounded-locomo-seed0-warm | 1540 | 0.710 | 0.821 | 0.554 | 667.7 | 17.8 | 18.6 |
| dense-locomo-seed0-warm | 1540 | 0.624 | 0.872 | 0.394 | 657.9 | 16.8 | 17.6 |
| hybrid-locomo-seed0-warm | 1540 | 0.710 | 0.923 | 0.573 | 666.1 | 17.7 | 18.5 |
| one_hop-locomo-seed0-warm | 1540 | 0.710 | 0.833 | 0.496 | 648.7 | 17.9 | 18.5 |
| summary_first-locomo-seed0-warm | 1540 | 0.296 | 0.326 | 0.252 | 694.3 | 17.0 | 17.3 |


## Per question type: session recall@20

| run (session_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.730 | 0.756 | 0.967 | 0.924 |
| bounded-locomo-seed0-warm | 0.613 | 0.617 | 0.896 | 0.865 |
| dense-locomo-seed0-warm | 0.759 | 0.735 | 0.917 | 0.894 |
| hybrid-locomo-seed0-warm | 0.770 | 0.799 | 0.977 | 0.949 |
| one_hop-locomo-seed0-warm | 0.646 | 0.665 | 0.898 | 0.875 |
| summary_first-locomo-seed0-warm | 0.301 | 0.297 | 0.297 | 0.433 |


## Per question type: turn recall@20

| run (turn_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.249 | 0.316 | 0.659 | 0.643 |
| bounded-locomo-seed0-warm | 0.242 | 0.259 | 0.659 | 0.638 |
| dense-locomo-seed0-warm | 0.197 | 0.169 | 0.457 | 0.467 |
| hybrid-locomo-seed0-warm | 0.259 | 0.242 | 0.683 | 0.655 |
| one_hop-locomo-seed0-warm | 0.224 | 0.195 | 0.587 | 0.582 |
| summary_first-locomo-seed0-warm | 0.179 | 0.123 | 0.244 | 0.373 |
