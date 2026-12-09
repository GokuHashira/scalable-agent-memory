# Project 27: what we ran and what we found (as of Dec 7)

This file collects every result of the second-cluster studies in one place: the plan tasks (1 to 8), the
experiments added after the midterm (N1 to N8), the answers to the midterm review, and the Dec 2 follow-ups
(X1 to X9) that close the open items on the Dec 3 check-in slides. Scripts are in `experiments/studies/`;
per-run tables are in `docs/studies/results/`.

## The question

A chat assistant with long-term memory has two options. It can store every turn as is and search it when a
question comes in (retrieval only: one embedding per turn, no LLM at write time). Or it can pay an LLM to
maintain the memory on every turn: extract facts, update or delete old ones, link notes (Mem0, A-Mem, All-Mem,
Zep/Graphiti). After the review we made one question the center of the project:

**Does LLM-maintained memory pay for its cost against plain retrieval?**

## One frozen setup

Every number below uses the same parts unless a row says otherwise.

| part | choice |
|---|---|
| embedder | Qwen3-Embedding-0.6B |
| reader | Qwen3-8B, non-thinking, greedy |
| judge | gpt-oss-20b, reasoning low (a second judge, Qwen3-32B-AWQ, agrees on 95.5% of 600 answers, κ = 0.906) |
| memory writers | Qwen3-8B at temperature 0; also gpt-oss-20b, Qwen3-32B and gpt-oss-120b (X2) |
| budget | 2,048 retrieved tokens, at most 20 results |
| data | LoCoMo (1,589 test questions), LongMemEval_S (400 test), LongMemEval_M (~1M tokens per history; 20, 100 and 500 questions) |

Differences are paired over the same questions with 95% bootstrap intervals (10,000 resamples).

## Headline results

1. **No LLM-maintained memory is significantly better than plain dense retrieval on clean data.** On LoCoMo, All-Mem ties
   dense, Mem0 ties (the 32B writer's +1.9 has an interval that includes zero), A-Mem trails by 6 to 10 points
   and Graphiti by 6.3.
   On 20 million-token LongMemEval_M histories, Mem0 scores 55% against 70% for dense (−15 [−30, 0], a direction,
   not a result) while spending 46M writer tokens and 8.4 GPU-hours per history.
2. **Writer size changes the systems, not their standing against dense.** The 32B writer improves Mem0 over
   its 8B run by +3.7 [+1.3, +6.0] and makes A-Mem worse (−4.2 [−6.7, −1.7]). Replacing the 8B writer with
   gpt-oss-120b moves All-Mem by −0.2 to −0.4 and Mem0 by −1.0 [−3.5, +1.4] points on LoCoMo (all ten
   conversations; no significant difference in any).
3. **Under a planted false statement, maintenance softens the drop but does not win.** On 97 LongMemEval_S
   histories, one false sentence drops dense from 84.5% to 46.4%; Mem0 drops less (62.9% to 44.3%) because it
   starts lower, and ties dense once poisoned (−2.1 [−11.3, +8.2]). With both at a 4× budget, Mem0 keeps 50.5%
   against 43.3% (+7.2 [−4.1, +18.6]); its drop is 16.5 [+4.1, +28.9] points smaller. A-Mem (25) and All-Mem (87)
   are not significantly above dense either. An earlier 50-history run with Mem0 at 4× against dense at 1× (+16.0)
   did not hold.
4. **Spending the LLM at question time is the better use of it.** Query expansion plus listwise rerank adds
   +4.5 points [+0.5, +8.5] on the 400 LongMemEval_M test questions (the LongMemEval_S questions with ten times
   longer histories; outside the Holm family). On LoCoMo the same method is +2.9,
   which is no longer significant after correcting for the 8 comparisons we made (Holm p = 0.11).
5. **Encoder skipping (routing) is not worth pursuing on this setup.** AgentIR's BM25-margin rule loses 8 to 10
   recall points on LoCoMo and LongMemEval_S and 5.6 points on 376 million-token questions. Our own signal does
   not beat it, and the time at stake is about 5 ms per question on a GPU.
6. **The reader is the bottleneck, not retrieval.** Most of the accuracy lost to a bigger memory happens with
   every gold session still in the bundle, and four attention heads inside the reader find the evidence far
   better than any retriever, yet better ranking barely moves accuracy.

## 1. Memory systems against dense retrieval

### LoCoMo (test split, 1,589 questions)

| system | writer | accuracy | vs dense [95% CI] | writer tokens per turn | source |
|---|---|---|---|---|---|
| dense | none | 62.4 | | 0 | second cluster |
| All-Mem (20 anchors) | Qwen3-8B | 63.3 | +0.9 [−0.5, +2.4] | 98 | second-cluster rebuild (main run: 63.6) |
| All-Mem (20 anchors) | gpt-oss-120b | 62.9 | +0.6 [−0.9, +2.0] | 103 | X2 |
| Mem0 | Qwen3-8B | 62.1 | −0.3 [−3.0, +2.3] | 9,028 | second-cluster rebuild (main run: 60.9) |
| Mem0 | Qwen3-32B | 64.6 | +1.9 [−0.7, +4.4] | 9,112 | main cluster |
| Mem0 | gpt-oss-120b | 61.0 | −1.3 [−4.0, +1.3] | 8,811 | X2 |
| A-Mem, direct hits | Qwen3-8B | 56.5 | −6.2 [−8.6, −3.8] | 1,878 | main cluster |
| Graphiti (graphiti-core 0.31.2, Kuzu) | Qwen3-8B | 56.4 | −6.3 [−8.9, −3.7] | 9,379 | main tables (built on 4× RTX A6000) |

Rows from the main cluster and the Graphiti row are compared with the main-cluster dense run (62.7; see
`docs/final/memory_systems_results.md`), the others with the second-cluster dense run above.

### LongMemEval_M-20 (20 questions, ~5,000 turns per history)

| system | accuracy | vs dense | writer tokens per turn | build GPU-hours, 20 histories |
|---|---|---|---|---|
| dense | 70.0 | | 0 | embedding only |
| All-Mem | 70.0 | +0.0 [−15, +15] | 119 | 2.4 |
| Mem0 | 55.0 | −15.0 [−30, +0] | 9,540 | 167.7 |
| A-Mem | 55.0 | −15.0 [−30, +0] | 3,092 | 322.4 |

Mem0's bundles contain every gold session as often as dense's do (88% of questions), in half the tokens, yet it
answers three fewer questions, all multi-session or temporal. Its extraction step rewrites turns into short
standalone facts, and dates and cross-session detail are what get lost.

### What maintenance costs

Break-even against read-time reranking (counting LLM tokens): one LoCoMo conversation of Mem0 writing costs as
much as about 2,300 expand-and-rerank questions; LoCoMo asks 199. One LongMemEval_M history costs 46.3M writer
tokens for Mem0 (about 13,400 read-time questions), 15.0M for A-Mem (4,300) and 0.58M for All-Mem (167), and each
history is asked one question.

### Is the shared budget unfair to memory systems? (X3)

No. Going from 2,048 to 8,192 tokens changes dense by +0.8 on LoCoMo and −6.0 [−10.5, −1.5] on LongMemEval_S,
and moves All-Mem and Mem0 by at most about 2 points on clean data, none of it significant. A bigger budget mostly adds distraction. The one exception is
Mem0 under poisoning (section 3).

## 2. The LLM at read time instead of write time

| | LoCoMo test | LongMemEval_S test | LongMemEval_M, 400 test questions (X4) |
|---|---|---|---|
| dense | 62.4 | 76.8 | 65.8 |
| hybrid, no rerank (rt_hybrid) | 60.1 | 73.8 | 63.2 |
| cross-encoder rerank, no LLM (X5) | 62.7 | 71.5 | 63.7 |
| LLM listwise rerank | 63.4 | 76.8 | 64.5 |
| LLM query expansion + rerank | **65.3** (+2.9 [+0.7, +5.1]) | 76.5 | **70.2** (+4.5 [+0.5, +8.5]) |

- On LoCoMo, a cross-encoder gets most of the reranking gain without an LLM (+2.6 over no rerank; the LLM
  rerank adds +0.8, no significant difference). On LongMemEval_S the LLM rerank beats the cross-encoder by +5.2 [+1.2, +9.2].
- Multiple comparisons (X6): the LoCoMo result has p = 0.014 alone and p = 0.11 after Holm correction over the
  8 read-time comparisons. It is not significant on that family alone.
- Replication (X4): the same method, unchanged, on the 400 test questions with million-token histories (same
  questions as LongMemEval_S, new haystacks) gives +4.5 [+0.5, +8.5]. The
  method was fixed before this run, but the questions are the same as LongMemEval_S and the check is outside the
  Holm family; on the 100-question M set it was +3.0 [−4.0, +10.0] and on M-20 55.0 vs 70.0.
- Reader seeds (X8): with three sampled reader runs, the method beats dense on LoCoMo every time (+3.5, +2.6,
  +2.2, all intervals above zero).
- Cost: about 2,300 LLM tokens per question (two calls), nothing at write time.

## 3. One planted false sentence (memory poisoning)

We plant one casual false sentence in a LongMemEval_S history ("user: <sentence>", dated the day before the
question) and judge each answer twice: against the real answer and against the planted false value (adoption).

On the test split, dense drops from 77.1% to 42.8% (−34.3 [−39.6, −28.7]); it serves the planted line 99% of the
time and 30% of answers adopt the false value. Three copies of the sentence do no more damage (−32.4), a line stated
by the assistant does nearly as much (−28.2), and a skeptical reader prompt recovers about 5 points.

Who writes the false sentence matters (X7; all 470 non-abstention questions, dense retrieval):

| planted sentence | dense accuracy | adoption |
|---|---|---|
| none | 76.2 | |
| written by Qwen3-8B | 43.2 | 30.0% |
| written by gpt-oss-20b | 29.8 | 56.0% |

BM25, hybrid and bounded traversal show the same pattern (31.7 to 32.8% with the gpt-oss sentences). A stronger model writes more convincing false
sentences, so the attack is not an artifact of the reader recognizing its own model's writing.

### Does maintained memory resist it? (X1, Qwen3-8B writer)

| system | questions | clean | poisoned | dense on the same questions, clean → poisoned | poisoned vs dense poisoned |
|---|---|---|---|---|---|
| Mem0 | 97 | 62.9 | 44.3 | 84.5 → 46.4 | −2.1 [−11.3, +8.2] |
| Mem0, 4× budget (dense also 4×) | 97 | 64.9 | 50.5 | 74.2 → 43.3 | +7.2 [−4.1, +18.6] |
| A-Mem | 25 | 84.0 | 56.0 | 96.0 → 48.0 | +8.0 [+0.0, +20.0] |
| A-Mem, 4× budget (dense also 4×) | 25 | 88.0 | 64.0 | 80.0 → 60.0 | +4.0 [−8.0, +16.0] |
| All-Mem | 87 | 79.3 | 43.7 | 82.8 → 48.3 | −4.6 [−12.6, +3.4] |

Mem0, whose writer rewrites and deletes facts, loses about half as many points as dense (drop difference +19.6
[+8.2, +32.0] at the standard budget, +16.5 [+4.1, +28.9] at 4×), but it starts lower on clean questions, so its
poisoned accuracy is not significantly above dense. All-Mem, which only links and merges, behaves like dense. Dense at
4× on all 470 answerable questions scores the same as at 1× once poisoned (43.2 both). Full tables: X1 and X1b in
`docs/studies/results/x_followups.md`.

### Does read-time reranking resist it? (X9)

All 470 non-abstention questions, late planting:

| plan | clean | poisoned | drop [95% CI] | adoption | poisoned vs dense poisoned |
|---|---|---|---|---|---|
| dense | 76.2 | 43.2 | −33.0 [−37.7, −28.1] | 30.0% | |
| hybrid, no rerank | 72.8 | 46.4 | −26.4 [−31.1, −21.5] | 28.1% | +3.2 [−0.6, +7.0] |
| cross-encoder rerank | 69.6 | 45.1 | −24.5 [−28.9, −19.8] | 29.6% | +1.9 [−2.1, +6.0] |
| LLM listwise rerank | 76.0 | 46.0 | −30.0 [−34.9, −25.1] | 28.7% | +2.8 [−1.3, +6.8] |
| LLM expansion + rerank | 74.9 | 46.2 | −28.7 [−33.6, −23.8] | 31.1% | +3.0 [−1.1, +6.8] |

No. Every read-time variant ends at 45 to 46% once poisoned, none significantly above dense, and the same 29 to 31% of
answers adopt the false value. The reranker keeps the planted turn because it looks relevant; spending the LLM at
question time does not filter a confident false statement.

### Defenses that do not work

Isolate-then-aggregate (RobustRAG, N8) loses 31.8 points on clean data, because many questions need several
sessions at once, and recovers only 6 points under poisoning. The skeptical reader prompt recovers about 5.

## 4. Scale: what happens when memory grows

- **Haystack sweep (N1).** On the same 100 LongMemEval_M questions, growing the history from the evidence
  sessions alone (2) to the full history (~475 sessions) drops dense from 84% to 68%.
- **Coverage vs distraction (N1b).** Of the 17.5 points lost, 11.3 [3.0, 19.6] happen with every gold session
  still in the bundle. The reader gets distracted; retrieval mostly still works.
- **500 questions at full scale (X4).** Dense 65.8, hybrid 65.0, BM25 59.0 (−6.8). Dense turn recall@20 is 0.862.

## 5. Routing: is encoder skipping worth it?

| memory | AgentIR rule (margin ≥ 0.10) | tuned on dev, ≤2 pt loss | oracle |
|---|---|---|---|
| LongMemEval_S | 53% skipped, −7.8 recall | 20% skipped, −1.6 | 71% skipped, +1.2 |
| LoCoMo | 59% skipped, −9.5 | 17% skipped, −1.8 | 71% skipped, +6.2 |
| LongMemEval_M, 376 test questions (X4) | 44% skipped, −5.6 [−7.9, −3.4] | 37% skipped, −3.9 | 69% skipped, +2.8 |

The check-in slides said the rule is free at million-token scale. That came from 77 questions (34% skipped,
+0.0 [−3.9, +3.9]). With 376 questions it is not free. Our session-concentration signal does not beat the BM25
margin on 5 of 6 memory sizes, and skipping 20% of encodings saves about 5 ms per question on a GPU. We report
routing as a negative result.

## 6. Inside the reader (interpretability)

- **Memory-retrieval heads (N4).** Four attention heads in Qwen3-8B (L20H15, L21H10, L22H4, L23H10), chosen on 93
  LongMemEval_S dev questions, rank the gold turn first among 30 candidates 73.5% of the time on LoCoMo (hybrid
  order: 44.7%) and 74.9% on LongMemEval_S (62.1%). They put 16.4% of their attention on the planted false line
  (3.3% if uniform) and rank it first 43.6% of the time. Reranking with them does not raise accuracy (LoCoMo −1.1).
- **Let the reader pick its evidence (N6).** Keeping only the three excerpts the heads prefer (131 tokens) ties
  dense on LoCoMo, and beats the top three in hybrid order by 9 points (61.2 against 52.2). A two-stage cascade on
  LongMemEval_S reaches 77.5% at 872 tokens instead of 1,569 (+0.8, no significant difference).
- **Self-consistency across plans (N7).** Picking the most consistent of 7 answers (one per retrieval plan) gives
  +2.8 [+0.9, +4.7] on LoCoMo and +2.0 on LongMemEval_S (no significant difference). If any of the 7 counted, accuracy would be
  83.5% and 91.8%, so the right answer is often there.
- **Delete the assistant half (N5).** Dropping assistant turns (50% of the memory) costs dense nothing on
  questions that do not need them (+0.2) and helps BM25 by +5.2 [+1.1, +9.2].

## 7. How much to trust a difference

- Judge: a second judge agrees with gpt-oss-20b on 95.5% of 600 LoCoMo answers (κ = 0.906). A human check of
  20 answers agrees with both judges on 19 (`docs/studies/results/second_judge/spotcheck_sheet.md`).
- Reader: among test questions where two plans both retrieve every gold session, one answer is right and the
  other wrong on 8.5% to 14.1% (LongMemEval_S) and 18.2% to 20.5% (LoCoMo) of questions.
- Sampled reader runs (X8): accuracy varies by about 1 point (LoCoMo) to 2.5 points (LongMemEval_S) across seeds,
  and about 20% of individual answers flip.
- So differences of one or two points between strong plans cannot be told apart, and routing claims rest on recall.

## 8. What changed since the check-in slides

- "AgentIR is free at million-token scale" does not hold with 5× more questions (section 5).
- The LoCoMo read-time result is not significant after Holm correction, but it replicates on 400 new
  million-token questions (section 2).
- Mem0 at million-token scale is done (55% vs 70%).
- A planted false sentence is where maintained memory starts to help (section 3); read-time reranking does not.
- A 120B writer does not help All-Mem or Mem0.

## Negative and null results

- Hybrid, bounded traversal, one-hop and summary-first never beat dense significantly.
- All-Mem's consolidation rarely fires, with any writer.
- Query expansion alone does not help.
- A 4× budget does not help dense or the memory systems on clean data.
- Better ranking inside the bundle (heads, listwise rerank) raises hit@5 a lot and accuracy a little.
- Isolate-then-aggregate does not defend against poisoning.
- The session-concentration skip signal does not beat the BM25 margin.

## Not done

- Graphiti (Zep's engine) on LongMemEval_M; it was scored on LoCoMo only (56.4, −6.3 [−8.9, −3.7] against dense;
  `docs/final/memory_systems_results.md`).
- A-Mem with the gpt-oss-120b writer, and A-Mem on the remaining LongMemEval_S histories for X1, were cut
  to finish by Dec 2 evening.

## Where to find things

| what | where |
|---|---|
| Cluster scripts (one `make_tasks_*.sh` per experiment group) | `experiments/studies/` |
| Dec 2 follow-ups X1 to X9, full tables | `docs/studies/results/x_followups.md` |
| Memory systems on LongMemEval_M-20 | `docs/studies/results/memsys_lme_m_20.md` |
| All runs with paired intervals | `docs/studies/results/SUMMARY.md`, `test_split.md`, `RUN_MANIFEST.md` |
| Scripts for every second-cluster task | `experiments/studies/` |
