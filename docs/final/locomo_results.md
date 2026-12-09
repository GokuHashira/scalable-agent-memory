# LoCoMo results on the frozen setup

Embedder `Qwen/Qwen3-Embedding-0.6B`; reader `Qwen/Qwen3-8B` (chain-of-note prompt, `configs/prompts/reader_locomo.txt`);
judge `openai/gpt-oss-20b` (LongMemEval judge prompts); budget 2,048 retrieved tokens and 20 results.
Test split: 1,589 questions, of which 357 are adversarial (446 across both splits; for these the correct answer is that the information is not
available). Differences are paired, with 95% bootstrap CIs from 10,000 resamples.

## Answer accuracy

| Evidence given to the reader | Accuracy | Δ vs hybrid [95% CI] | Turn recall@20 | Mean tokens |
|---|---|---|---|---|
| Gold evidence turns | 76.9 | +15.4 [+12.9, +17.9] | 100.0 | 58 |
| All-Mem, budget-matched (20 turns) | 63.6 | — (see below) | 74.6 | 738 |
| One-hop | 63.3 | +1.8 [−0.4, +4.2] | 75.5 | 729 |
| Dense | 62.7 | +1.2 [−1.1, +3.6] | 74.6 | 738 |
| Bounded traversal | 62.3 | +0.8 [−1.5, +3.1] | 74.7 | 728 |
| Hybrid | 61.5 | — | 75.1 | 716 |
| All-Mem, paper setting (10 turns) | 58.9 | −2.6 [−4.9, −0.3] | 66.1 | 377 |
| BM25 | 54.2 | −7.3 [−9.7, −5.0] | 58.3 | 675 |
| Full history, most recent 16K tokens | 51.9 | −9.6 [−12.4, −6.7] | — | 16,189 |
| Summary-first | 44.1 | −17.4 [−20.2, −14.4] | 41.4 | 759 |
| Full history, most recent 2K tokens | 27.4 | −34.1 [−37.1, −31.0] | — | 2,039 |
| Random turns | 24.1 | −37.4 [−40.4, −34.2] | 3.2 | 689 |

- The four embedding-based plans are statistically indistinguishable (61–63%) and sit about 15 points below
  the gold-evidence ceiling.
- Retrieval beats reading the recent history: hybrid with 716 tokens is 9.6 points above the most recent 16K
  tokens.
- Accuracy includes the adversarial questions, which is why random turns reach 24%; see the per-type table
  below.
- Turn recall@20 is not reported for the full-history bundles: they hold hundreds of turns in recency order,
  so the first 20 say nothing about coverage.

Raw paired comparisons, including per question type: `accuracy_locomo_vs_hybrid.md`.

## Accuracy by question type, and the whole-history baseline

The whole-history baseline gives the reader the entire conversation (20,752 tokens on average, nothing
truncated). Overall it scores 58.0, which is 3.5 points below hybrid [−6.2, −0.8] at 29 times the tokens.

| Evidence given to the reader | All | single-hop (n=673) | multi-hop (n=225) | temporal (n=257) | open-domain (n=77) | adversarial (n=357) | answerable only (n=1,232) |
|---|---|---|---|---|---|---|---|
| Gold evidence turns | 76.9 | 79.0 | 54.7 | 68.9 | 42.9 | 100.0 | 70.2 |
| All-Mem, 20 turns | 63.6 | 71.2 | 41.8 | 61.9 | 42.9 | 68.6 | 62.1 |
| One-hop | 63.3 | 73.1 | 34.2 | 61.9 | 42.9 | 68.6 | 61.8 |
| Dense | 62.7 | 69.5 | 40.4 | 63.4 | 35.1 | 69.2 | 60.8 |
| Bounded traversal | 62.3 | 73.6 | 30.2 | 58.8 | 35.1 | 69.7 | 60.1 |
| Hybrid | 61.5 | 70.6 | 37.3 | 58.8 | 39.0 | 66.4 | 60.1 |
| All-Mem, 10 turns | 58.9 | 65.2 | 32.0 | 58.8 | 33.8 | 69.5 | 55.8 |
| Whole history (20.7K tokens) | 58.0 | 73.7 | 39.1 | 56.8 | 36.4 | 45.7 | 61.5 |
| BM25 | 54.2 | 60.8 | 21.3 | 50.2 | 26.0 | 71.4 | 49.2 |
| Recent 16K tokens | 51.9 | 62.1 | 31.1 | 44.0 | 27.3 | 56.9 | 50.5 |
| Summary-first | 44.1 | 39.4 | 20.9 | 39.7 | 29.9 | 73.9 | 35.5 |
| Recent 2K tokens | 27.4 | 12.2 | 7.6 | 5.8 | 18.2 | 86.0 | 10.4 |
| Random turns | 24.1 | 6.1 | 3.1 | 1.9 | 14.3 | 89.4 | 5.2 |

- **On answerable questions the whole history matches retrieval** (61.5 against 60.1–62.1 for the embedding
  plans). Its overall deficit comes entirely from the adversarial questions: with the whole conversation in
  context the reader declines only 45.7% of the time, against 66–70% with a retrieved bundle. More context
  makes the reader answer when it should not.
- **The gold-evidence ceiling on answerable questions is 70.2**, not 76.9: adversarial questions have no gold
  evidence, so their gold bundle is empty and the reader always declines. The headroom between retrieval and
  gold on answerable questions is about 8–10 points.
- **Multi-hop is where every system is weakest** (30–42 with retrieval, 54.7 with gold evidence).
- **Bundles with little relevant evidence score high on adversarial questions for the wrong reason** (random
  turns 89.4, recent 2K tokens 86.0): the reader declines because it has nothing to go on. Adversarial accuracy
  must be read together with answerable accuracy.

Raw comparison for the whole-history baseline: `accuracy_locomo_fullhist_vs_hybrid.md`.

## Controls: hybrid + reranker and hybrid + MMR

Both reorder hybrid's top-50 fused candidates and run under the same budget (`mem27.retrieval.controls`).

| Plan | Accuracy | Δ vs hybrid [95% CI] | Turn recall@20 | Δ turn recall [95% CI] | p95 ms |
|---|---|---|---|---|---|
| Hybrid | 61.5 | — | 75.1 | — | 18.7 |
| Hybrid + cross-encoder rerank (`ms-marco-MiniLM-L-6-v2`) | 63.2 | +1.8 [−0.5, +4.0] | 80.3 | +5.2 [+3.8, +6.6] | 30.7 |
| Hybrid + MMR (λ = 0.7) | 63.3 | +1.8 [−0.4, +4.2] | 76.4 | +1.3 [−0.5, +3.0] | 19.4 |

- The reranker improves evidence recall significantly (+5.2 points of turn recall@20) for 12 ms more p95
  latency; the accuracy gain (+1.8) is not significant at this sample size.
- MMR changes neither recall nor accuracy significantly.
- Neither control separates from dense, one-hop or bounded traversal on accuracy (reranker against dense:
  +0.6 [−1.6, +2.8]).

Raw comparison: `accuracy_locomo_controls_vs_hybrid.md`; recall for all plans: `retrieval_table_locomo_with_controls.md`.

## All-Mem against dense retrieval

All-Mem is our from-paper reimplementation (`allmem/allmem.py`), run through `mem27.baselines.allmem_frozen`:
full histories, memory built once per conversation, writer model `Qwen/Qwen3-8B`.

| Setting | Accuracy | Δ vs dense [95% CI] | Turn recall@20 | Mean tokens |
|---|---|---|---|---|
| All-Mem, paper setting (10 anchors) | 58.9 | −3.8 [−5.9, −1.8] | 66.1 | 377 |
| All-Mem, budget-matched (20 anchors) | 63.6 | +0.9 [−0.6, +2.3] | 74.6 | 738 |
| Dense | 62.7 | — | 74.6 | 738 |

- With the same 20-turn budget, All-Mem returns the same evidence set as dense retrieval for 1,894 of the 1,986
  questions (95%) and has identical turn recall.
- Its consolidation almost never fires: in ten conversations (5,882 turns) the diagnoser proposed 8 operations
  and 1 was executed.
- In the paper setting it loses 3.8 points because it reads half as much evidence.

Raw comparison: `accuracy_locomo_allmem_vs_dense.md`.

## Maintenance cost per ingested turn

| System | LLM calls | LLM tokens | Texts embedded | Other |
|---|---|---|---|---|
| Simple plans, eager refresh (R0) | 0 | 0 | 2.00 | 49.3 ms; 464 summary tokens re-read |
| Simple plans, lazy refresh (R1) | 0 | 0 | 1.05 | 19.2 ms; 34 summary tokens |
| Simple plans, batched refresh (R2) | 0 | 0 | 1.05 | 22.4 ms; 39 summary tokens |
| All-Mem, writer Qwen3-8B | 0.084 | 98 (96 prompt, 2 completion) | 1.00 | 4.0 links per turn |

Simple-plan figures are from `ingest_cost_locomo.md` (every conversation fed from empty, one turn at a time,
summaries and links maintained, deferred work flushed and included). All-Mem figures are from the
`maintenance.json` of its run: 496 LLM calls and 576K LLM tokens for 5,882 turns.

## Limits of these results

- One dataset and one writer model for All-Mem in this table. Mem0, A-Mem, Graphiti and All-Mem with larger
  writers (gpt-oss-20b, Qwen3-32B) are reported in `memory_systems_results.md`.
- The All-Mem implementation deviates from the paper (LLM-free online writing, one diagnosis call per 12
  turns); see the docstring of `allmem/allmem.py`.
- Verdicts for the All-Mem paper setting were first produced by a gpt-oss-20b server belonging to a concurrent
  job on the same node (a port clash, since fixed) and were then reproduced from cache by a dedicated judge job
  with the same model and settings.
