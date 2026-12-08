# Response to the midterm review (Furong, Nov 28)

The review made three points. This note answers each one with what we ran after it, on one frozen setup:
Qwen3-Embedding-0.6B, Qwen3-8B reader (non-thinking, greedy), gpt-oss-20b judge, 2,048 retrieved tokens and
at most 20 results, the same reader and judge for every system. Unless marked otherwise, numbers are on the
test split (LongMemEval_S 400 questions, 376 with gold turns; LoCoMo 1,589, 1,230 with gold turns), and
differences are paired bootstrap 95% CIs (10,000 resamples).

Sources: `docs/studies/results/review_routing.md`, `review_frozen.md`, `test_split.md` (this branch) and
`docs/final/memory_systems_results.md` on `gkdev` (Gokul's memory-system runs). Scripts are in `experiments/studies/`.

## 1. Is encoder skipping still an open question?

Mostly no, and we now say so in the report.

What is at stake: on the frozen setup dense retrieval takes 28.8 ms per query (p50, query encoding on GPU
included) against 1.9 ms for BM25 on LongMemEval_S. The midterm's 350 ms was on CPU. Skipping 20% of encodings saves about 5 ms per query on GPU.

AgentIR's BM25-margin rule is the baseline. BM25 first, dense as the fallback, turn recall@20:

| memory | AgentIR rule (margin ≥ 0.10) | BM25 margin, tuned on dev, ≤2 pt loss | session concentration, tuned on dev, ≤2 pt loss | oracle |
|---|---|---|---|---|
| LongMemEval_S | 53% skipped, −7.8 [−10.4, −5.4] | 20% skipped, −1.6 [−2.9, −0.4] | 15% skipped, −2.4 [−3.9, −1.1] | 71% skipped, +1.2 |
| LoCoMo | 59% skipped, −9.5 [−11.5, −7.5] | 17% skipped, −1.8 [−2.9, −0.9] | 13% skipped, −1.0 [−1.9, +0.0] | 71% skipped, +6.2 |
| LongMemEval_M, 102 sessions | 40% skipped, −5.2 [−10.4, −1.3] | 23% skipped, −1.3 [−3.9, +0.0] | 0% skipped | 74% skipped, +1.5 |
| LongMemEval_M, full history (77 questions) | 34% skipped, +0.0 [−3.9, +3.9] | 0% skipped | 0% skipped | 71% skipped, +5.2 |
| LongMemEval_M, full history, all 500 questions (376 test) | 44% skipped, −5.6 [−7.9, −3.4] | 37% skipped, −3.9 [−5.9, −2.0] | – | 69% skipped, +2.8 |

(The LongMemEval_M rows are the 100-question haystack sweep, 77 test questions with gold turns.)

- AgentIR's rule is not at parity on our setup: it skips about half the encodings and loses 7.8 to 9.5 points
  of turn recall on LongMemEval_S and LoCoMo, and 5.6 points on all 500 LongMemEval_M questions. An earlier
  77-question run had suggested it was free at that scale; with five times the questions it is not.
- The session-concentration signal does not beat the BM25 margin. Over the whole skip-rate curve the BM25 margin
  keeps more recall at the same skip rate on 5 of the 6 memory sizes we tested (by +0.3 to +1.7 points on
  average). At matched accuracy the two tie: with the dev-tuned thresholds, both lose 1.5 points of accuracy on
  LongMemEval_S (−1.5 [−3.0, +0.0], 20% vs 14% skipped) and 0.6 on LoCoMo.
- The headroom is real but not cheap to get: an oracle could skip 71% of encodings with no loss, but no signal
  we tried gets near it. Together with the 5 ms at stake, we treat routing as a careful negative result and
  moved the main question to point 3, as the review suggested.

The session-concentration signal here is the simple version in Gokul's cascade script; Kaousheik's full signal (task K5) is
run through the same script separately.

## 2. One frozen setup, and how much to trust accuracy

Every number we now report uses the setup above; the old tables with bge-base, Qwen2.5-7B and three dataset
conversions are no longer quoted (V2 reruns my reference retrievers on Qwen3; Gokul's audit retired the old
baseline numbers).

On the frozen setup the best plan no longer flips in a way that matters:

| test split | dense | hybrid | bounded traversal | one-hop | BM25 |
|---|---|---|---|---|---|
| LongMemEval_S turn recall@20 | 0.953 | 0.891 | 0.936 | 0.924 | 0.762 |
| LongMemEval_S accuracy (Δ vs dense) | 76.8 | −1.8 [−5.8, +2.0] | −1.0 [−4.5, +2.5] | −2.2 [−5.8, +1.2] | −7.5 [−12.0, −3.2] |
| LoCoMo turn recall@20 | 0.747 | 0.751 | 0.747 | 0.755 | 0.583 |
| LoCoMo accuracy (Δ vs dense) | 62.4 | +0.4 [−2.0, +2.6] | +0.6 [−1.6, +3.0] | +0.9 [−1.3, +3.2] | −8.2 [−10.8, −5.6] |

Dense, hybrid, bounded traversal and one-hop are statistically tied on accuracy on both datasets; BM25 and
summary-first are clearly worse. Dense has the best turn recall on LongMemEval_S; on LoCoMo the four are within
0.01.

Reader noise, measured directly: among test questions where two plans' bundles both contain every gold session,
the share where one answer is judged right and the other wrong is 8.5% to 14.1% on LongMemEval_S and 18.2% to
20.5% on LoCoMo. Even two almost identical dense retrievers (Gokul's plan and my reference retriever, same embedder)
disagree on 8.5% of such questions. So accuracy differences of a few points between strong plans are not
resolvable, and routing and retrieval claims rest on recall. The judge is not the main noise source: a second
judge (Qwen3-32B-AWQ) agrees with gpt-oss-20b on 95.5% of 600 LoCoMo answers (κ = 0.906).

## 3. Does LLM-maintained memory pay for itself?

This is now the main question. Simple plans need no LLM at write time and one embedded text per turn. The
memory systems call a writer LLM for every ingested turn. As the alternative we also measured spending the same
LLM at read time (one or two calls per question: query expansion and listwise reranking).

LoCoMo, 1,589 test questions (memory-system rows from Gokul's runs; read-time rows from mine; the dense baseline is
62.7 in Gokul's run and 62.4 in mine, same configuration):

| evidence source | writer | accuracy | vs dense [95% CI] | writer LLM calls / turn | writer LLM tokens / turn | embedded texts / turn | read-time LLM tokens / question |
|---|---|---|---|---|---|---|---|
| dense retrieval | none | 62.7 | | 0 | 0 | 1.0 | 0 |
| All-Mem, 20 turns | Qwen3-8B | 63.6 | +0.9 [−0.6, +2.3] | 0.084 | 98 | 1.00 | 0 |
| All-Mem, 20 turns | Qwen3-32B | 62.7 | +0.1 [−1.6, +1.7] | 0.095 | 102 | 1.01 | 0 |
| Mem0 | Qwen3-8B | 60.9 | −1.8 [−4.3, +0.8] | 1.0 | 9,033 | 5.85 | 0 |
| Mem0 | Qwen3-32B | 64.6 | +1.9 [−0.7, +4.4] | 1.0 | 9,112 | 6.61 | 0 |
| A-Mem, direct hits | Qwen3-8B | 56.5 | −6.2 [−8.6, −3.8] | 2.0 | 1,878 | 4.93 | 0 |
| read-time rerank (40 candidates) | none | 63.4 | +1.1 [−1.1, +3.3] (vs 62.4) | 0 | 0 | 1.0 | 1,988 |
| read-time expansion + rerank | none | 65.3 | +2.9 [+0.7, +5.1] (vs 62.4) | 0 | 0 | 1.0 | 2,315 |

- No LLM-maintained memory is resolved as better than dense retrieval. The best is Mem0 with a 32B writer
  (+1.9, interval includes zero) at about 9,100 writer tokens per ingested turn.
- Spending the same 8B model at read time is the only approach that is better than dense on LoCoMo
  (+2.9 [+0.7, +5.1]), at about 2,300 LLM tokens per question and nothing at write time. After a Holm correction
  over the 8 read-time comparisons it is not significant (p = 0.11), but the same method, unchanged, gains
  +4.5 [+0.5, +8.5] on 400 new LongMemEval_M questions (~1M tokens each), and a stronger writer (gpt-oss-120b)
  does not help All-Mem or Mem0.
- Break-even, counting LLM tokens: Mem0 (8B) spends about 5.3M writer tokens per LoCoMo conversation (588
  turns), the cost of about 2,300 expand-and-rerank questions; LoCoMo asks 199 per conversation. A-Mem's break-even
  is about 480 questions. All-Mem is cheap (about 25 questions' worth) but adds no accuracy. On LongMemEval_M,
  where each ~5,000-turn history gets one question, the gap is far larger. Measured writer tokens per history
  are 577K for All-Mem, 46.3M for Mem0 and 15.0M for A-Mem (14 histories so far). At 3,456 read-time tokens per
  question, those equal about 167, 13,400 and 4,300 questions.
- Writer size does not rescue the systems: with gpt-oss-20b or Qwen3-32B, All-Mem's consolidation fires more often
  (1 operation in ten conversations with 8B, 40 with 20B, 63 with 32B) but accuracy does not move; A-Mem gets
  worse with the 20B writer (−2.9 [−5.2, −0.6]).

LongMemEval_M (20 test questions, ~1M tokens per history; `docs/studies/results/memsys_lme_m_20.md`):

| evidence source | accuracy | vs dense [95% CI] | writer tokens / turn | build GPU-hours, 20 histories |
|---|---|---|---|---|
| dense retrieval | 70.0 | | 0 | embedding only |
| All-Mem (8B writer) | 70.0 | +0.0 [−15, +15] | 119 | 2.4 |
| Mem0 (8B writer) | 55.0 | −15.0 [−30, +0] | 9,540 | 167.7 |

Mem0's bundles contain every gold session as often as dense's do (88% of questions), yet it answers three fewer
questions, all of them multi-session or temporal. A-Mem has 14 of 20 histories built (6 correct on them, against 9
for dense and All-Mem and 6 for Mem0); the rest finish on Dec 3;
Graphiti/Zep on full histories is Kaousheik's run (K2, K3). With 20 questions the intervals are about ±15 points, so
LongMemEval_M serves as a cost measurement and a sanity check, not as an accuracy comparison.

### Why simple retrieval is hard to beat: what limits accuracy

Two further results explain why LLM-written memory has little room to help:

- Most of the accuracy lost to a bigger memory is the reader, not retrieval. On 100 LongMemEval_M questions,
  growing the history from the evidence sessions alone to the full ~475 sessions costs dense retrieval 17.5
  points; 11.3 [3.0, 19.6] of them happen with every gold session still in the bundle (distraction), 6.8 from
  sessions that dropped out (coverage).
- Better ranking inside the bundle does not turn into accuracy. Four attention heads in the reader, picked on
  93 dev questions, rank the gold turn first among 30 candidates 73.5% of the time on LoCoMo (hybrid order:
  44.7%), and query expansion plus listwise rerank lifts turn hit@5 from 0.628 to 0.802, but end-to-end accuracy
  moves by at most three points.

### A cost the review did not ask about: memory poisoning

One casual false sentence planted in a LongMemEval_S history, dated the day before the question, drops dense
retrieval from 77.1% to 42.8% (−34.3 [−39.6, −28.7], test split). Dense retrieves the planted line 99% of the
time and 30% of answers adopt the false value. A reader prompt that discounts isolated remarks recovers only about
5 points. Repeating the line three times does no more damage; a line stated by the assistant does nearly as much.
None of the simple plans have a defense. We then tested whether LLM-maintained memory filters such lines at write
time: on 97 histories Mem0 starts 21.6 points below dense on clean data (62.9 vs 84.5) and ties it once poisoned
(44.3 vs 46.4); with both at a 4× budget it keeps 50.5 against 43.3 (+7.2 [−4.1, +18.6], not resolved), while
its drop is 16.5 [+4.1, +28.9] points smaller. All-Mem and A-Mem behave like dense. Maintenance softens the drop
but does not win. A false sentence written by a stronger model
(gpt-oss-20b) is worse still: dense falls to 29.8% and 56% of answers adopt it.

## What is still open

- A-Mem on LongMemEval_M (14 of 20 histories built and scored here, the rest on Dec 3), Zep (Kaousheik).
- Kaousheik's own session-concentration signal through the cascade script (K5).
- The 20-answer human spot check of the judge (V, Dec 2).
