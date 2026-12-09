# LLM-maintained memory systems on the frozen setup

Status: Dec 7, 2026. All memory-system runs on the frozen setup are in this document.

Setup: embedder `Qwen/Qwen3-Embedding-0.6B`, reader `Qwen/Qwen3-8B` (non-thinking, greedy), judge
`openai/gpt-oss-20b`, 2,048 retrieved tokens and at most 20 results. Every system ingests whole histories turn
by turn, stops at retrieval and writes `bundles.jsonl`; the same reader and judge score every row. Differences
are paired bootstrap, 10,000 resamples, 95% intervals. Cost is per ingested turn.

## LoCoMo (10 conversations, 5,882 turns; 1,589 test questions, turn recall on the 1,230 with gold turns)

| Evidence source | Writer | Accuracy | vs dense [95% CI] | Turn recall@20 | Evidence tokens | LLM calls / turn | LLM tokens / turn | Embedded texts / turn | Seconds / turn |
|---|---|---|---|---|---|---|---|---|---|
| Gold evidence turns | — | 76.9 | | 100.0 | 58 | | | | |
| Dense retrieval | — | 62.7 | | 74.6 | 738 | 0 | 0 | 1.0 | |
| Hybrid retrieval | — | 61.5 | −1.2 [−3.6, +1.1] | 75.1 | 716 | 0 | 0 | 1.0 | |
| All-Mem, 20-turn budget | Qwen3-8B | 63.6 | +0.9 [−0.6, +2.3] | 74.6 | 738 | 0.084 | 98 | 1.00 | 0.14 |
| All-Mem, 20-turn budget | gpt-oss-20b | 62.3 | −0.4 [−2.0, +1.1] | 74.3 | 735 | 0.091 | 116 | 1.01 | 0.17 |
| All-Mem, 20-turn budget | Qwen3-32B | 62.7 | +0.1 [−1.6, +1.7] | 74.2 | 733 | 0.095 | 102 | 1.01 | 0.28 |
| All-Mem, paper setting (10 turns) | Qwen3-8B | 58.9 | | 66.1 | 377 | 0.084 | 98 | 1.00 | 0.14 |
| All-Mem, paper setting (10 turns) | gpt-oss-20b | 58.8 | | 66.1 | 386 | 0.091 | 116 | 1.01 | 0.17 |
| All-Mem, paper setting (10 turns) | Qwen3-32B | 58.3 | | 66.5 | 390 | 0.095 | 102 | 1.01 | 0.28 |
| Mem0 | Qwen3-8B | 60.9 | −1.8 [−4.3, +0.8] | 76.4 | 573 | 1.0 | 9,033 | 5.85 | 1.87 |
| Mem0 | gpt-oss-20b | 60.9 | −1.8 [−4.4, +0.8] | 74.3 | 588 | 1.0 | 8,865 | 5.80 | 3.95 |
| Mem0 | Qwen3-32B | 64.6 | +1.9 [−0.7, +4.4] | 77.0 | 615 | 1.0 | 9,112 | 6.61 | 4.52 |
| A-Mem, authors' retrieval | Qwen3-8B | 53.2 | −9.4 [−11.9, −7.0] | 56.4 | 1,979 | 2.0 | 1,892 | 4.93 | 3.79 |
| A-Mem, authors' retrieval, repeat run | Qwen3-8B | 54.5 | −8.2 [−10.8, −5.7] | 57.3 | 1,976 | 2.0 | 1,878 | 4.93 | 4.17 |
| A-Mem, direct hits only (same memory as the repeat run) | Qwen3-8B | 56.5 | −6.2 [−8.6, −3.8] | 65.9 | 1,964 | 2.0 | 1,878 | 4.93 | 4.17 |
| A-Mem, authors' retrieval | gpt-oss-20b | 52.7 | −10.0 [−12.5, −7.6] | 54.6 | 1,980 | 2.0 | 2,066 | 4.99 | 4.65 |
| A-Mem, direct hits only | gpt-oss-20b | 53.6 | −9.1 [−11.6, −6.7] | 58.3 | 1,979 | 2.0 | 2,066 | 4.99 | 4.65 |
| A-Mem, authors' retrieval | Qwen3-32B | 47.1 | −15.6 [−18.3, −13.0] | 46.8 | 1,958 | 2.0 | 2,676 | 4.74 | 22.4 |
| A-Mem, direct hits only | Qwen3-32B | 52.3 | −10.4 [−12.9, −7.9] | 54.6 | 1,966 | 2.0 | 2,676 | 4.74 | 22.4 |
| Graphiti (graphiti-core 0.31.2, Kuzu; see note) | Qwen3-8B | 56.4 | −6.3 [−8.9, −3.7] | 66.3 | 620 | 4.44 | 9,379 | 9.92 | 11.97 |

Seconds per turn are wall time inside the adapter with ten histories ingested in parallel on one H100 that also
serves the writer; they are comparable across rows of this table, not across hardware.

Graphiti was built on a different machine (4× RTX A6000, writer temperature 1.0, Graphiti's
default) and scored unchanged with the same reader, judge and budget (`runs/graphiti-locomo-t1`). Its seconds per
turn are writer LLM seconds on that machine, not comparable with the rows above. About 30% of its returned items are
entity summaries that point to no turn (scored as memory text, no turn credit), and 13 bundles are empty because a
graph query failed (9 of them test questions).

Observations

- Mem0 is the one system a larger writer helps. With Qwen3-32B it reaches 64.6: +3.7 [+1.3, +6.0] over Mem0
  with Qwen3-8B, a difference outside the run-to-run noise, with 30% more memories stored (10,006 against
  7,716). Against dense retrieval that is +1.9 [−0.7, +4.4], no significant difference, with turn recall +2.4
  [+0.1, +4.7], at about 9,100 LLM tokens per ingested turn. The 20B writer (gpt-oss-20b, a different model
  family) gave no gain, so the effect is not monotone in writer size across families. 116 of 5,882 responses
  from the 32B writer were unparseable and dropped (2.0%; 8B: 0.7%, 20B: none).
- No system is significantly better than dense retrieval. All-Mem at the same budget is statistically indistinguishable from
  it, Mem0 is 1.8 points lower with an interval that includes zero, A-Mem is 9.4 points lower, Graphiti 6.3 points
  lower.
- A stronger writer changes what the systems do, not how well they answer. With gpt-oss-20b All-Mem's
  consolidation executed 40 operations in ten conversations (38 merges, 2 updates) against 1 with Qwen3-8B (and 63
  with Qwen3-32B: 57 merges, 6 updates, accuracy +0.1 [−1.6, +1.7] against dense), and
  Mem0 had no failed writes against 20 failed adds and 39 unparseable responses with Qwen3-8B. Accuracy moved by
  −1.3 [−2.8, +0.3] for All-Mem and 0.0 [−2.5, +2.5] for Mem0.
- All-Mem with a 20-turn budget returns the same evidence set as dense retrieval for 1,894 of 1,986 questions.
- A-Mem's low recall comes from its retrieval, not from the budget: per question it returns 45 notes of which 31
  were reached by following links from a hit, in the order hit, its links, next hit; about 6 direct hits fit in
  a 20-note bundle. With direct hits only (18.7 notes fit the token budget, because each note carries its
  generated context, keywords and tags) turn recall rises from 57.3 to 65.9 and accuracy from 54.5 to 56.5,
  still 6.2 points below dense retrieval on the same turns. The remaining gap is therefore in what A-Mem
  embeds and returns (the turn plus generated attributes), not in link expansion.
- For A-Mem the stronger writer is worse, not neutral: with gpt-oss-20b direct-hit turn recall falls from 65.9
  to 58.3 and accuracy from 56.5 to 53.6 (−2.9 [−5.2, −0.6]). That writer rewrites neighbouring notes about
  twenty times as often (1.13 neighbour updates per turn against 0.06) and writes longer attributes, so fewer
  notes fit the budget (16.2 against 18.7) and each note's embedded text drifts further from the turn it stores.
- With Qwen3-32B A-Mem falls further: direct-hit accuracy 52.3 (−4.2 [−6.7, −1.7] against its 8B run), turn
  recall 54.6, 3.51 neighbour updates per turn and 12.5 notes per bundle. 724 of 11,764 writer replies (6.2%)
  were unusable for A-Mem's parser. The larger the writer, the more A-Mem rewrites its notes and the worse its
  retrieval gets: 0.06, 1.13 and 3.51 neighbour updates per turn give direct-hit recall 65.9, 58.3 and 54.6.
- Run-to-run variation: the two A-Mem runs with identical settings (writer temperature 0) differ by 1.3 points
  of accuracy [−0.6, +3.1], because batched serving is not bit-reproducible. Differences of about a point
  between memory-system rows are within that noise.

Deviations from the authors' settings, the same for every system unless noted: the question itself is the
retrieval query (A-Mem's agent first asks an LLM for keywords); 20 results (A-Mem and All-Mem default to 10;
All-Mem is reported at both); writer temperature 0 (A-Mem's default is 0.7); open-weight writers of 8B, 20B and 32B
parameters where the papers used GPT-4o-class models, so these numbers are not comparable with the papers'.

## LongMemEval_S, 100-question subset (stratified by question type, seed 0; 100 histories, 49,111 turns)

Question ids: `docs/final/lme_s_100_ids.txt`. Simple-plan rows are the same 100 questions taken from the runs
on all 400 test questions; the subset is easier than the full test set (dense 84.0 here, 76.2 on all 400).

| Evidence source | Writer | Accuracy | vs dense [95% CI] | Turn recall@20 | Evidence tokens | LLM tokens / turn | Seconds / turn |
|---|---|---|---|---|---|---|---|
| Gold evidence turns | — | 89.0 | | 100.0 | 177 | | |
| Dense retrieval | — | 84.0 | | 98.2 | 1,548 | 0 | |
| Bounded | — | 84.0 | | 97.0 | 1,740 | 0 | |
| Hybrid retrieval | — | 82.0 | | 93.0 | 1,794 | 0 | |
| BM25 | — | 76.0 | | 82.0 | 1,861 | 0 | |
| All-Mem, 20-turn budget | Qwen3-8B | 82.0 | −2.0 [−8.0, +4.0] | 97.4 | 1,584 | 116 | 0.14 |
| All-Mem, paper setting (10 turns) | Qwen3-8B | 78.0 | −6.0 [−14.0, +2.0] | 94.8 | 1,082 | 116 | 0.14 |
| Mem0 | Qwen3-8B | 71.0 | −13.0 [−23.0, −3.0] | 91.1 | 702 | 9,536 | 5.28 |
| A-Mem, direct hits only | Qwen3-8B | 72.0 | −12.0 [−20.0, −4.0] | 87.7 | 1,841 | 3,093 | 7.19 |
| A-Mem, authors' retrieval | Qwen3-8B | 71.0 | −13.0 [−21.0, −5.0] | 84.4 | 1,825 | 3,093 | 7.19 |

Mem0 ingestion here: 49,111 LLM calls, 459 million prompt and 8.9 million completion tokens, 107,909 memories,
372 failed adds and 392 unparseable responses (0.8% each), 4 h 16 min on one H100 including reading and judging.
With 100 questions the minimum detectable difference at 80% power is about 15 points, so only large gaps are
significant on this subset.

## Runs

LoCoMo: `runs/allmem-locomo`, `runs/allmem_k20-locomo`, `runs/allmem-gptoss20b-locomo`,
`runs/allmem_k20-gptoss20b-locomo`, `runs/allmem-qwen32b-locomo`, `runs/allmem_k20-qwen32b-locomo`,
`runs/mem0-locomo`, `runs/mem0-gptoss20b-locomo`, `runs/mem0-qwen32b-locomo`, `runs/amem-locomo`,
`runs/amem-v2-locomo` (repeat run), `runs/amem_direct-v2-locomo`, `runs/amem-gptoss20b-locomo`,
`runs/amem_direct-gptoss20b-locomo`, `runs/amem-qwen32b-locomo`, `runs/amem_direct-qwen32b-locomo`,
`runs/graphiti-locomo-t1`.

LongMemEval_S subset: `runs/allmem-lme_s_100`, `runs/allmem_k20-lme_s_100`, `runs/mem0-lme_s_100`,
`runs/amem-lme_s_100`, `runs/amem_direct-lme_s_100`.

Each holds `bundles.jsonl`, `answers.jsonl`, `metrics.json` and `maintenance.json`.
