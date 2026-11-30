# Retrieval table (local evidence metrics)

Questions: `data/locomo/questions.jsonl`. Each row is a run directory under `runs/`.

| run | n | S-R@5 | S-R@20 | T-R@20 | mean tokens | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| bm25-locomo-seed0-warm | 1540 | 0.738 | 0.902 | 0.583 | 676.3 | 0.9 | 1.3 |
| bounded-locomo-seed0-warm | 1540 | 0.802 | 0.878 | 0.743 | 727.9 | 18.1 | 18.7 |
| dense-locomo-seed0-warm | 1540 | 0.787 | 0.927 | 0.746 | 737.6 | 17.0 | 18.1 |
| hybrid-locomo-seed0-warm | 1540 | 0.802 | 0.946 | 0.754 | 715.9 | 18.0 | 18.7 |
| hybrid_mmr-locomo-seed0-warm | 1540 | 0.790 | 0.937 | 0.768 | 744.0 | 18.7 | 19.4 |
| hybrid_rerank-locomo-seed0-warm | 1540 | 0.848 | 0.950 | 0.802 | 740.5 | 27.7 | 30.7 |
| one_hop-locomo-seed0-warm | 1540 | 0.802 | 0.892 | 0.755 | 730.0 | 18.2 | 18.8 |
| summary_first-locomo-seed0-warm | 1540 | 0.432 | 0.463 | 0.424 | 757.7 | 17.3 | 17.6 |


## Per question type: session recall@20

| run (session_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.732 | 0.774 | 0.968 | 0.917 |
| bounded-locomo-seed0-warm | 0.708 | 0.664 | 0.946 | 0.911 |
| dense-locomo-seed0-warm | 0.827 | 0.779 | 0.964 | 0.961 |
| hybrid-locomo-seed0-warm | 0.828 | 0.832 | 0.990 | 0.965 |
| hybrid_mmr-locomo-seed0-warm | 0.849 | 0.804 | 0.970 | 0.965 |
| hybrid_rerank-locomo-seed0-warm | 0.852 | 0.807 | 0.990 | 0.972 |
| one_hop-locomo-seed0-warm | 0.718 | 0.687 | 0.958 | 0.930 |
| summary_first-locomo-seed0-warm | 0.377 | 0.409 | 0.464 | 0.554 |


## Per question type: turn recall@20

| run (turn_recall@20) | multi-hop | open-domain | single-hop | temporal |
|---|---|---|---|---|
| bm25-locomo-seed0-warm | 0.290 | 0.324 | 0.679 | 0.661 |
| bounded-locomo-seed0-warm | 0.456 | 0.459 | 0.840 | 0.824 |
| dense-locomo-seed0-warm | 0.557 | 0.474 | 0.806 | 0.833 |
| hybrid-locomo-seed0-warm | 0.508 | 0.434 | 0.842 | 0.832 |
| hybrid_mmr-locomo-seed0-warm | 0.580 | 0.480 | 0.836 | 0.836 |
| hybrid_rerank-locomo-seed0-warm | 0.614 | 0.499 | 0.876 | 0.859 |
| one_hop-locomo-seed0-warm | 0.500 | 0.474 | 0.848 | 0.817 |
| summary_first-locomo-seed0-warm | 0.322 | 0.316 | 0.431 | 0.526 |
