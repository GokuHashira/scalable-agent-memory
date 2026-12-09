# LongMemEval_S results on the frozen setup

Data: the project's conversion (`python -m mem27.data.longmemeval`), 500 questions, 246,750 turns, 100 dev / 400 test.
Embedder `Qwen/Qwen3-Embedding-0.6B`; reader `Qwen/Qwen3-8B` (`configs/prompts/reader.txt`); judge
`openai/gpt-oss-20b`; budget 2,048 retrieved tokens and 20 results. Differences are paired against hybrid, with
95% bootstrap CIs from 10,000 resamples.

## Answer accuracy (test, 400 questions)

| Evidence given to the reader | Accuracy | Δ vs hybrid [95% CI] | Turn recall@20 | Mean tokens |
|---|---|---|---|---|
| Gold evidence turns | 83.8 | +9.0 [+4.8, +13.2] | 100.0 | 371 |
| Bounded traversal | 76.8 | +2.0 [−1.8, +6.0] | 93.6 | 1,749 |
| Dense | 76.2 | +1.5 [−2.5, +5.5] | 95.3 | 1,568 |
| One-hop | 75.0 | +0.2 [−4.0, +4.5] | 92.4 | 1,747 |
| Hybrid | 74.8 | — | 89.1 | 1,808 |
| Summary-first | 71.8 | −3.0 [−7.2, +1.0] | 86.9 | 1,714 |
| BM25 | 66.5 | −8.2 [−12.2, −4.2] | 76.2 | 1,841 |
| Most recent 16K tokens of history | 20.0 | −54.8 [−60.0, −49.5] | — | 16,382 |
| Random turns | 8.5 | −66.2 [−71.0, −61.3] | 1.9 | 2,044 |
| Most recent 2K tokens of history | 8.2 | −66.5 [−71.2, −61.5] | — | 2,046 |

- The four embedding-based plans are statistically indistinguishable at n = 400 (75–77%), about 7–9 points
  below the gold-evidence ceiling. BM25 is 8 points lower.
- A recency window is not a substitute for retrieval here: a history is about 100K tokens, and the most recent
  16K reach 20%.
- Gold (83.8), random (8.5) and the recency windows (8.2, 20.0) reproduce the numbers in `findings.md` for the
  same bundles (83.8, 8.5, 8.5, 20.2), which were produced with a different serving stack (llama.cpp). The
  retrieval rows are new: they use the Qwen embedder and the project's plan classes rather than the bge-base reference
  retrievers.

## Accuracy by question type (test)

| Evidence | single-session-user (n=56) | single-session-assistant (n=45) | single-session-preference (n=24) | multi-session (n=106) | temporal-reasoning (n=107) | knowledge-update (n=62) | abstention (n=24) |
|---|---|---|---|---|---|---|---|
| Gold evidence turns | 94.6 | 88.9 | 33.3 | 84.0 | 82.2 | 91.9 | 83.3 |
| Bounded traversal | 91.1 | 100.0 | 29.2 | 66.0 | 73.8 | 88.7 | 75.0 |
| Dense | 94.6 | 93.3 | 29.2 | 70.8 | 67.3 | 90.3 | 75.0 |
| One-hop | 94.6 | 97.8 | 16.7 | 67.0 | 69.2 | 87.1 | 79.2 |
| Hybrid | 92.9 | 97.8 | 41.7 | 58.5 | 72.0 | 87.1 | 75.0 |
| Summary-first | 83.9 | 91.1 | 33.3 | 61.3 | 68.2 | 85.5 | 79.2 |
| BM25 | 91.1 | 82.2 | 20.8 | 45.3 | 68.2 | 83.9 | 75.0 |
| Most recent 16K tokens | 28.6 | 28.9 | 16.7 | 7.5 | 16.8 | 33.9 | 66.7 |
| Random turns | 16.1 | 2.2 | 4.2 | 8.5 | 7.5 | 9.7 | 91.7 |
| Most recent 2K tokens | 10.7 | 6.7 | 0.0 | 7.5 | 6.5 | 14.5 | 95.8 |

- The gap to gold evidence is concentrated in multi-session questions (58–71 with retrieval, 84 with gold) and
  temporal reasoning (67–74 against 82). Single-session and knowledge-update questions are close to the ceiling.
- Per-type cells have 24–107 questions each; differences of a few points between plans within a type are not
  significant.

## Retrieval (470 questions with gold evidence, dev and test)

| Plan | Session recall@5 | Session recall@20 | Turn recall@20 | Mean tokens |
|---|---|---|---|---|
| BM25 | 0.838 | 0.904 | 0.752 | 1,843 |
| Dense | 0.905 | 0.988 | 0.947 | 1,568 |
| Hybrid | 0.894 | 0.965 | 0.885 | 1,810 |
| Summary-first | 0.842 | 0.880 | 0.863 | 1,730 |
| One-hop | 0.894 | 0.935 | 0.913 | 1,752 |
| Bounded traversal | 0.894 | 0.947 | 0.925 | 1,753 |

These agree with the October runs on the raw conversion (`docs/midterm/retrieval.md`) to within 0.002. Index
build on one H100: BM25 32 s, dense 588 s, summaries 233 s, links 43 s.

Encoder skipping on this conversion (`skip_cascade_lme_s_dense.md`): always using BM25 costs 19.1 points of turn
recall@20 [−22.9, −15.3]; BM25 would have sufficed for 71.3% of queries.

Raw tables: `accuracy_lme_s_vs_hybrid.md`, `retrieval_table_lme_s.md`, `skip_cascade_lme_s_{dense,hybrid}.md`.
