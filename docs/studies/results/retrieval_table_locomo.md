# Retrieval table (local evidence metrics)

Questions: `data/locomo/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-locomo-seed0-warm | 1540 | 0.738 | 0.902 | 0.583 | 676.3 | 1.2 | 1.7 |
| bounded-locomo-seed0-warm | 1540 | 0.800 | 0.878 | 0.744 | 727.5 | 29.3 | 30.6 |
| dense-locomo-seed0-warm | 1540 | 0.786 | 0.927 | 0.747 | 738.0 | 28.1 | 29.5 |
| hybrid-locomo-seed0-warm | 1540 | 0.800 | 0.946 | 0.754 | 716.0 | 29.0 | 30.6 |
| one_hop-locomo-seed0-warm | 1540 | 0.800 | 0.892 | 0.755 | 729.8 | 29.1 | 30.6 |
| summary_first-locomo-seed0-warm | 1540 | 0.432 | 0.462 | 0.422 | 757.9 | 28.3 | 29.6 |


## Per question type: session recall@20

| run (session_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.732 | 0.774 | 0.968 | 0.917 |
| bounded-locomo-seed0-warm | 0.703 | 0.664 | 0.946 | 0.914 |
| dense-locomo-seed0-warm | 0.828 | 0.777 | 0.964 | 0.961 |
| hybrid-locomo-seed0-warm | 0.830 | 0.837 | 0.990 | 0.965 |
| one_hop-locomo-seed0-warm | 0.719 | 0.687 | 0.958 | 0.930 |
| summary_first-locomo-seed0-warm | 0.379 | 0.398 | 0.461 | 0.554 |


## Per question type: turn recall@20

| run (turn_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.290 | 0.324 | 0.679 | 0.661 |
| bounded-locomo-seed0-warm | 0.456 | 0.459 | 0.840 | 0.827 |
| dense-locomo-seed0-warm | 0.559 | 0.474 | 0.807 | 0.833 |
| hybrid-locomo-seed0-warm | 0.510 | 0.434 | 0.842 | 0.832 |
| one_hop-locomo-seed0-warm | 0.502 | 0.474 | 0.847 | 0.817 |
| summary_first-locomo-seed0-warm | 0.322 | 0.316 | 0.428 | 0.526 |
