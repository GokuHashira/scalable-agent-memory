# Maintenance cost per ingested turn: simple plans on locomo

10 histories, 5882 turns, encoder `Qwen/Qwen3-Embedding-0.6B`. Every history is fed from empty, one turn at a time, with session summaries and semantic links maintained. No LLM is called.

| policy | LLM calls | embedded texts | summary tokens | link lists changed | ms: embed | ms: BM25 | ms: index | ms: summary | ms: links | ms total | p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R0 | 0 | 2.00 | 464 | 5.52 | 21.01 | 0.038 | 0.021 | 28.09 | 0.144 | 49.31 | 43.46 |
| R1 | 0 | 1.05 | 34 | — | 16.70 | 0.046 | 0.014 | 2.31 | 0.079 | 19.15 | 16.85 |
| R2 | 0 | 1.05 | 39 | — | 16.68 | 0.038 | 0.013 | 5.63 | 0.052 | 22.41 | 17.10 |

All columns are per ingested turn. *Embedded texts* counts the turn itself plus re-embedded session summaries. *Summary tokens* is the size of the sessions re-summarised. *Link lists changed* is the number of notes whose semantic-link list changed on an insert (eager policy only, counted while a history has under 400 turns). Deferred work (R1, R2) is flushed at the end of each history and included.
