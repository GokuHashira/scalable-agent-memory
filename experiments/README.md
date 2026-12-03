# Workstream V after the review: runs on Nexus, new experiments, findings

Vinayak, Dec 1 2026. This covers everything I ran after the Nov 28 review: my part of the team plan (V1 to V8)
and a few experiments that are not in the plan. Every number here was produced on UMIACS Nexus with the frozen
setup below. Only finished runs are reported. Things still running are listed at the end and are not quoted
anywhere.

Point-by-point answers to the midterm review (routing, frozen setup, does LLM-maintained memory pay for itself)
are in [`docs/v/RESPONSE_TO_REVIEW.md`](../docs/v/RESPONSE_TO_REVIEW.md).

Branch: `vgdev` = `gkdev` (8140014) + my commits. Gokul's code is included because the dataset pipeline and the
memory-system adapters are his.

## Setup

Same frozen setup as the team plan (Nov 30):

| | |
|---|---|
| Embedder | Qwen/Qwen3-Embedding-0.6B |
| Reader | Qwen/Qwen3-8B, non-thinking, greedy, `configs/prompts/reader.txt` (LoCoMo: `reader_locomo.txt`) |
| Judge | openai/gpt-oss-20b, reasoning effort low, LongMemEval judge prompts, `--j2-endpoint ''` |
| Memory-system writer | Qwen/Qwen3-8B, temperature 0 |
| Budget | 2,048 retrieved tokens, at most 20 turns |
| Data | my LongMemEval converter (hashed session ids, 100 dev / 400 test), Gokul's LoCoMo converter |
| Serving | vLLM 0.11.0, torch 2.8 (cu128), transformers 4.57 |

Unless a table says otherwise, accuracy is over all questions of the dataset (LongMemEval_S: 500, LoCoMo:
1,986 including 446 adversarial), and every difference is a paired bootstrap 95% CI (10,000 resamples) against
the reference row named in the table. LongMemEval_M-20 has only 20 questions, so its intervals are about
±15 points; treat those rows as a sanity check, not as evidence.

Numbers to quote are the test-split ones in `docs/v/results/test_split.md` (LongMemEval_S 400, LoCoMo
1,589), because dev was used for tuning elsewhere in the project. They are produced from the same runs by
`experiments/nexus/test_split_tables.py`. Every conclusion below holds on the test split; where the test-split
number differs in a way that matters, it is given next to the all-question one.

Nothing in my experiments was tuned on test questions. The read-time prompts, the 40-candidate rerank depth,
the 72-word excerpt cut, the poisoning setup and the skeptic reader prompt were each written once, before any
result for them existed, and were not changed afterwards. The depth sweep (10 / 20 / 80) was run later and all
of it is reported. The attention heads (N4) were selected on LongMemEval_S dev only.

## Where things are

| Path | What |
|---|---|
| `experiments/nexus/` | everything I wrote to run on Nexus: job queue, task generators, analysis scripts |
| `experiments/nexus/novel_*.py` | the new experiments (haystack sweep, read-time LLM, poisoning, distraction split) |
| `scripts/vref_retrieve.py`, `src/mem27/eval/embed.py` | V2: my reference retrievers, now with `--emb-model` / `--query-prefix` |
| `configs/prompts/reader_skeptic.txt` | the defense prompt used in the poisoning experiment |
| `docs/final/lme_m_20_ids.txt` | V3: the 20 LongMemEval_M test question ids (stratified by type, seed 0) |
| `docs/v/results/SUMMARY.md` | every finished run in one place (accuracy, recall, tokens, CIs) |
| `docs/v/results/RUN_MANIFEST.md` | per run: questions attempted / answered / failed, hardware, Slurm job, command |
| `docs/v/results/novel/` | haystack-sweep retrieval tables, the distraction split, cascades at LongMemEval_M scale |
| `docs/v/results/v6/`, `v7/` | failure taxonomy, second-judge agreement and the spot-check sheet |
| `docs/v/results/V4_install_report.md`, `V5_review.md` | the install report and the review of Gokul's commit |

No data is in the repo. Datasets are rebuilt by the converters; run directories stay on Nexus
(`/fs/nexus-projects/megascenesdata/mem27_v/runs`, some moved to `/fs/nexus-projects/genwildsplat/vinayakg/mem27_v`).
The run files behind the quoted rows (bundles, answers, metrics, maintenance, read-time cost, planted sentences)
are also on Zaratan at `/scratch/zt1/project/cmsc848n/user/vinayakg/v_nexus_runs_dec1`, readable by the class group.

## How it was run

Nexus gives us several small queues instead of one big one: `vulcan-high/medium/default` (2 jobs each), their
H200 versions, `tron` (4 GPUs in total), and the pre-emptible `vulcan-scavenger` and `scavenger`. Instead of
writing one sbatch per experiment I used a small pull queue:

- `worker.sbatch` is submitted on every account / partition / QoS (`submit.sh`). Each worker runs one slot per
  GPU (or one slot per pair of 16 GB A4000s with `WORKER_TP=2`, which serve Qwen3-8B with tensor parallel 2).
- A task is a short bash file in `queue/pending/` with a header: minimum GPU memory, expected hours, and the
  tasks it waits for. A slot claims a task with an atomic rename, runs it, and moves it to `done/` or `failed/`.
  On pre-emption the running task goes back to `pending/`.
- `watchdog.sh` (login node) retries failed tasks up to three times, and every 10 minutes merges the
  memory-system outputs and rebuilds `results/SUMMARY.md` and `RUN_MANIFEST.md`.
- `t_eval.sh` brings up the reader and judge inside the task on its own GPU (both at once on a 48 GB card, one
  after the other on 24 GB) and refuses to finish if the judge returned empty verdicts (see "Bugs" below).

Task generators: `make_tasks_A.sh` (data and pipelines), `make_tasks_B.sh` (memory systems, reader and judge,
V2), `make_tasks_C.sh` (V6, V7), `make_tasks_N.sh` and `make_tasks_N2.sh` (new experiments). Environments and
models: `setup_envs.sbatch`, `fetch.sbatch`.

```bash
source experiments/nexus/env_nexus.sh       # paths are for Nexus; change B= for another cluster
sbatch experiments/nexus/setup_envs.sbatch   # three venvs: vllm (+ mem27), memsys (Mem0), amem (A-Mem)
sbatch experiments/nexus/fetch.sbatch        # models, LongMemEval cleaned, LoCoMo, tiktoken files
bash experiments/nexus/make_tasks_A.sh       # then B, C, N, N2
bash experiments/nexus/submit.sh             # workers on every queue
python experiments/nexus/collect.py --runs $B/runs --data $B/data --out $B/results
```

## Plan tasks (V1 to V8)

### V1. Share the runs behind findings §3.2 to §3.5

Done. The 212 run directories from Zaratan plus `findings.md` and `docs/` are on Nexus at
`/fs/nexus-projects/genwildsplat/vinayakg/mem27_v/v1_zaratan_runs`.

### V2. Reference retrievers on the Qwen embedder

`scripts/vref_retrieve.py` now takes the embedding model and query instruction as options, so the §3.2 to §3.5
numbers could be rerun on Qwen3-Embedding-0.6B instead of bge-base. LongMemEval_S, all 500 questions:

| retriever (2,048 tokens) | accuracy | Δ vs dense (Gokul's plan) | turn recall@20 | session recall@20 |
|---|---|---|---|---|
| reference BM25 | 68.0 | −7.8 [−11.8, −3.8] | 0.773 | 0.910 |
| reference dense (Qwen3) | 75.2 | −0.6 [−3.2, +2.0] | 0.949 | 0.988 |
| reference hybrid (RRF) | 72.8 | −3.0 [−6.4, +0.6] | 0.884 | 0.961 |

Budget sweep (reference hybrid):

| cap (tokens) | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|
| accuracy | 50.6 | 63.2 | 69.8 | 72.8 | 70.6 | 68.4 |
| turn recall@20 | 0.573 | 0.726 | 0.817 | 0.884 | 0.912 | 0.917 |

- With Qwen3 the reference dense retriever matches Gokul's dense plan (75.2 vs 75.8), so the harness agrees with
  his implementation. Session recall@20 is 0.988, against 0.940 for bge-base in findings §3.2 (that table was
  on the 400 test questions, this one on all 500).
- The §3.5 shape holds on the new embedder: accuracy rises to 2,048 tokens and then falls, even though recall
  keeps going up. 8,192 tokens is 4.4 points below 2,048 (68.4 vs 72.8). More context hurts this reader.
- The old bge-base tables in `findings.md` should be labelled harness validation; these are the ones to quote.

### V3. LongMemEval_M conversion and the 20-question subset

Done. `python -m mem27.data.longmemeval` on `longmemeval_m_cleaned.json`, then `scripts/make_subset.py --split
test --n 20 --seed 0`. Histories are about 1M tokens each (5,322 turns on average, 106,449 turns in total). Ids
in `docs/final/lme_m_20_ids.txt`. Per type: temporal 6, multi-session 5, knowledge-update 3, single-session-user
3, single-session-assistant 2, preference 1.

### V4. Six plans on LongMemEval_M-20

`scripts/run_dataset.py` (Gokul's pipeline). Recall table in `docs/v/results/retrieval_table_lme_m_20.md`.

| plan | accuracy | turn recall@20 | session recall@20 |
|---|---|---|---|
| dense | 70.0 | 0.814 | 0.902 |
| BM25 | 65.0 | 0.657 | 0.824 |
| bounded traversal | 65.0 | 0.716 | 0.853 |
| one-hop | 60.0 | 0.745 | 0.853 |
| summary-first | 55.0 | 0.598 | 0.676 |
| hybrid | 45.0 | 0.814 | 0.843 |

Hybrid at 45.0 looks bad, but on 20 questions it is noise: on the 100-question LongMemEval_M set used in N1
(same history length), hybrid is 71.0 and dense 68.0. The 100-question numbers are the ones to use for M.

### V5. Review of Gokul's commit 4793235

Approved, details in `docs/v/results/V5_review.md`. `reader_locomo.txt` keeps the chain-of-note structure and
the `Final answer:` line. The `_with_role` change does not touch LongMemEval rendering: 0 of 270,617
LongMemEval_S turns start with `user: ` or `assistant: `; every LoCoMo turn starts with its speaker name, which
was printed twice before. The judge call (`--judge-endpoint` gpt-oss-20b, `--j2-endpoint ''`) is the right one.

### V6. Failure taxonomy (LoCoMo and LongMemEval_S)

`scripts/taxonomy.py` on the six plans; output in `docs/v/results/v6/`. Wrong answers by most frequent mode:

- LongMemEval_S, dense (121 wrong of 500): mostly reader errors (temporal 19, aggregation 18, preference 13)
  and false abstentions (16). Retrieval is not the main problem for dense or bounded.
- LongMemEval_S, BM25 (161 wrong): partial retrieval (49) and turn misses (25) dominate.
- LoCoMo, dense (760 wrong): turn misses 150, hallucinated answers to adversarial questions 144, extraction
  errors 128. Summary-first fails mostly because retrieval misses the session (673 of 1,084).

### V7. Second judge and the spot-check sheet

`experiments/nexus/v7_second_judge.py`. 600 LoCoMo answers drawn evenly from the six plans (seed 0), judged
again by `Qwen/Qwen3-32B-AWQ` (the official Qwen checkpoint) under vLLM, non-thinking, with the same LongMemEval
judge prompts (`configs/prompts/judge.txt` through `mem27.eval.judge.judge_prompt`). The midterm ran Qwen3-32B as
Q8_0 in llama.cpp, so both versions are quantised.

- Agreement 95.5%, Cohen's κ = 0.906, 27 disagreements. Accuracy 58.7% (gpt-oss) vs 60.8% (Qwen3-32B).
- By type: adversarial 99.1%, single-hop 96.7%, temporal 93.6%, multi-hop 91.7%, open-domain 85.7% (lowest).
- `docs/v/results/v7/spotcheck_sheet.md` has 20 answers with both labels and an empty column for the human
  check. I will fill it in by the evening of Dec 2.

### V8. Memory systems on LongMemEval_M-20

Gokul's adapters (`scripts/run_{allmem,mem0,amem}_frozen.py`), one history per task, writer Qwen3-8B on the
task's GPU. Install report in `docs/v/results/V4_install_report.md` (both Mem0 and A-Mem run against a local
endpoint with no OpenAI-only code paths).

All-Mem and Mem0 are finished on all 20 histories (full tables in `docs/v/results/memsys_lme_m_20.md`):

| | accuracy | Δ vs dense | turn recall@20 | evidence tokens | writer LLM tokens per ingested turn | build GPU-hours, 20 histories |
|---|---|---|---|---|---|---|
| dense | 70.0 | | 0.814 | 1,395 | 0 | embedding only |
| All-Mem, paper setting (10 anchors) | 70.0 | +0.0 [−15, +15] | 0.784 | 934 | 119 | 2.4 |
| All-Mem, 20 anchors | 65.0 | −5.0 [−15, +0] | 0.784 | 1,503 | 119 | 2.4 |
| Mem0 | 55.0 | −15.0 [−30, +0] | 0.794 | 632 | 9,540 | 167.7 |

All-Mem made about 410 writer calls per history (0.08 per turn, 577K LLM tokens per history) and its
consolidation did very little: a handful of merges per history, almost no updates or splits. This matches Gokul's
LoCoMo runs, where All-Mem returned the same evidence set as dense retrieval for 95% of questions.

Mem0 calls the writer once per turn and spends 9,540 tokens each time: 46.3M writer tokens and about 8.4
GPU-hours per history. It stores 2.3 memories per turn and embeds 12 texts per turn (searches plus writes).
Its bundles hold every gold session as often as dense does (0.88 of questions) in less than half the tokens,
and it still answers three fewer questions. The losses are in multi-session (2 of 5 against 4 of 5) and temporal
reasoning (2 of 6 against 3 of 6), the two types that need several facts and their dates. That fits what the
extraction step does: it rewrites each turn into short standalone facts, and cross-session detail and dates are
what get dropped. With 20 questions the interval reaches zero, so this is a direction, not a result. It does
agree with Gokul's LoCoMo run with the same writer (−1.8 [−4.3, +0.8]).

A-Mem is still running (see the end).

## Main-plan tables on Nexus (inputs to V6 and V7)

I regenerated Gokul's LoCoMo and LongMemEval_S six-plan runs on Nexus because his run directories on Zaratan are
not readable from my account. Retrieval numbers match his (LoCoMo dense turn recall@20 0.747 vs 74.6 in
`docs/final/memory_systems_results.md`).

| plan | LongMemEval_S (500) | LoCoMo (1,986) |
|---|---|---|
| dense | 75.8 | 61.7 |
| bounded | 75.6 (−0.2 [−3.4, +3.0]) | 62.3 (+0.6 [−1.5, +2.6]) |
| hybrid | 75.0 (−0.8 [−4.2, +2.8]) | 62.7 (+1.0 [−1.0, +3.0]) |
| one-hop | 73.2 (−2.6 [−5.8, +0.6]) | 62.2 (+0.5 [−1.5, +2.4]) |
| summary-first | 72.0 (−3.8 [−7.4, −0.2]) | 45.4 (−16.3 [−18.9, −13.8]) |
| BM25 | 67.8 (−8.0 [−12.0, −4.0]) | 54.8 (−6.9 [−9.2, −4.6]) |

## New experiments (not in the plan)

### N1. Same questions, bigger memory: a haystack-size sweep

`experiments/nexus/novel_haystack.py`. 100 LongMemEval_M test questions (stratified, seed 0, ids in
`docs/v/results/novel_hay_question_ids.txt`). This is a separate draw from the 20 V3 questions; 6 of the 20 are
also in the 100. For each question I keep its evidence sessions and add the first k
distractor sessions of one fixed random order of that history, for k = 0, 25, 50, 100, 200 and all (~475; "all"
is the unmodified M history, 535,576 notes for the 100 histories, the same count as in `data/lme_m`). The
haystacks are nested and the questions and evidence never change, so any drop comes from the extra
distractors alone.

| sessions per history | 2 | 27 | 52 | 102 | 202 | 475 |
|---|---|---|---|---|---|---|
| dense, turn recall@20 | 0.988 | 0.982 | 0.977 | 0.947 | 0.937 | 0.884 |
| BM25, turn recall@20 | 0.845 | 0.837 | 0.801 | 0.780 | 0.755 | 0.727 |
| dense, accuracy | 84.0 | 79.0 | 80.0 | 77.0 | 74.0 | 68.0 |
| hybrid, accuracy | 80.0 | 73.0 | 76.0 | 78.0 | 73.0 | 71.0 |
| bounded, accuracy | 85.0 | 79.0 | 78.0 | 71.0 | 73.0 | 66.0 |
| BM25, accuracy | 70.0 | 72.0 | 72.0 | 67.0 | 66.0 | 60.0 |

Accuracy falls by 16 points for dense from the evidence-only haystack to the full M history, while recall@20
only falls by 0.10.

### N1b. Why bigger memory hurts: coverage vs distraction

`experiments/nexus/novel_distraction.py`. accuracy = p·a1 + (1−p)·a0, where p is the share of questions whose
bundle holds every gold session, a1 the accuracy when it does and a0 when it does not. The change from k0 to
k is split symmetrically into coverage (p moved), distraction (a1 moved) and a residual (a0 moved). Full table
in `docs/v/results/novel/distraction.md`. At the full M haystack:

| plan | Δ accuracy | coverage | distraction | p(all gold) | accuracy when all gold present |
|---|---|---|---|---|---|
| dense | −17.5 [−26.8, −8.2] | −6.8 [−11.6, −2.6] | −11.3 [−19.6, −3.0] | 0.91 | 0.727 |
| bounded | −19.6 [−28.9, −11.3] | −9.2 [−14.2, −4.5] | −10.9 [−19.7, −3.2] | 0.88 | 0.729 |
| hybrid | −9.3 [−18.6, +0.0] | −7.5 [−12.3, −3.4] | −3.5 [−11.8, +5.3] | 0.88 | 0.765 |
| BM25 | −10.3 [−19.6, −1.0] | −11.1 [−17.5, −4.3] | +1.9 [−7.2, +11.3] | 0.75 | 0.740 |

(97 of the 100 questions have gold sessions, hence −17.5 here vs −16 in the N1 table.) For the dense
retrievers about two thirds of the loss is distraction. The evidence is still in the bundle, but the reader gets
the question wrong more often, because the rest of the bundle now holds closer distractors. For BM25 the loss is
all coverage.

### N1c. The AgentIR skip rule at LongMemEval_M scale

From the same pipeline runs (`docs/v/results/novel/skip_cascade_hay_kall_dense.md`). On LongMemEval_S the
AgentIR BM25-margin rule costs 7.8 points of turn recall. On the full M haystack (77 test questions with gold
turns) it skips 33.8% of query encodings at no measurable loss: +0.000 [−0.039, +0.039]. This is the fixed
AgentIR threshold (margin ≥ 0.10), not retuned. The oracle could skip
71.4% and gain +0.052. Kaousheik's session-concentration signal, tuned on dev, chose to skip nothing at M scale.

Update, Dec 2 (X4): with all 500 LongMemEval_M questions (376 test questions with gold turns) the same rule skips
44% and loses 5.6 points [−7.9, −3.4]. The "no loss at M scale" above was a 77-question result and does not hold.

### N2. Spend the LLM at read time, not write time

`experiments/nexus/novel_readtime.py`. Mem0, A-Mem and All-Mem call the writer for every turn whether or not
anything is ever asked. The alternative spends the same 8B model once per question:

- `rt_hybrid`: no LLM, BM25 + Qwen3 dense with RRF (the baseline),
- `rt_expand`: one call writes three search queries and a hypothetical answer; everything is fused with RRF,
- `rt_rerank`: one call reads the top 40 candidates (each cut to 72 words, with date and speaker) and lists the
  ones needed, most important first,
- `rt_both`: expansion, then the rerank.

| | LoCoMo acc | LoCoMo turn hit@5 | LME_S acc | LME_S turn hit@5 | LLM tokens / question |
|---|---|---|---|---|---|
| dense (Gokul's plan) | 61.7 | 0.633 | 75.8 | 0.898 | 0 |
| rt_hybrid | 59.5 | 0.616 | 72.8 | 0.885 | 0 |
| rt_expand | 61.5 | 0.614 | 72.6 | 0.889 | ~300 |
| rt_rerank | 62.8 | 0.785 | 76.2 | 0.932 | ~2,000 to 3,400 |
| rt_both | 64.7 (+2.9 [+1.0, +4.9] vs dense) | 0.802 | 75.2 | 0.943 | ~2,300 to 3,500 |

- The rerank moves turn hit@5 on LoCoMo from 0.633 to 0.802 (+17 points). On LongMemEval_S it adds +0.035
  (rerank) to +0.045 (expand + rerank) over dense. For comparison, the midterm's per-question oracle had +0.07
  of hit@5 headroom over the best single plan (bge-base setup), and none of our six routers captured any of it.
- On LoCoMo, expansion + rerank beats dense by 2.9 points with an interval that excludes zero. It is the only
  method in this whole study that is significantly better than dense on LoCoMo.
- On LongMemEval_S, where dense already has 0.95 turn recall, it buys nothing measurable in accuracy.
- Query expansion alone does not help anywhere.
- On the full LongMemEval_M haystack (100 questions): dense 68.0, `rt_rerank` 68.0, `rt_both` 71.0 (+3.0
  [−4.0, +10.0]). Too few questions to separate them.
- Test split (LoCoMo 1,589): `rt_both` 65.3 vs dense 62.4, +2.9 [+0.7, +5.1]; against `rt_hybrid` (same
  packer, see below) it is +5.2 (65.3 vs 60.1).
- Cost: at the LongMemEval rate of 3,456 read-time tokens per question (`rt_both`), the writer tokens of one
  LongMemEval_M history pay for about 167 questions for All-Mem (577K tokens), about 13,400 for Mem0 (46.3M)
  and about 4,300 for A-Mem (15.0M, from the 14 histories finished so far). Each history gets one question.
  On LongMemEval_M-20 itself `rt_both` does not help either (55.0 vs 70.0 for dense, 20 questions).

Mean LLM tokens per question (`readtime_cost.json`; `rt_both` includes the expansion call):

| | LoCoMo prompt / completion | LongMemEval_S prompt / completion |
|---|---|---|
| rt_expand (1 call) | 150 / 140 | 156 / 145 |
| rt_rerank (1 call, 40 candidates) | 1,949 / 39 | 3,380 / 26 |
| rt_both (2 calls) | 2,134 / 181 | 3,284 / 172 |
| rt_rerank, 10 / 20 / 80 candidates | 604 / 1,051 / 3,846 prompt | 976 / 1,800 / 6,583 prompt |

Packing: the reranked order is packed with my harness packer (`mem27.eval.packing.pack`, 2,048 tokens, 20 results,
whole turns; the 72-word cut is only what the reranking call sees). It differs from Gokul's `pack_to_budget` in one way:
the passage that crosses the cap is truncated and kept if at least 32 tokens fit, where `pack_to_budget` stops.
So these bundles fill a little more of the budget (about 1,980 tokens on LongMemEval_S against 1,570 for dense).
`rt_hybrid` uses the same packer and is the like-for-like baseline.

How deep should the rerank read? (`rt_rerank` with 10 / 20 / 40 / 80 candidates, test split)

| candidates | 10 | 20 | 40 | 80 |
|---|---|---|---|---|
| LoCoMo accuracy (dense 62.4) | 59.4 | 60.5 | 63.4 | 64.8 (+2.4 [+0.1, +4.7]) |
| LongMemEval_S accuracy (dense 76.8) | 74.0 | 74.5 | 76.8 | 73.8 |

On LoCoMo, accuracy rises with every doubling of how much the model reads. On LongMemEval_S nothing beats dense,
and 80 candidates is worse than 40.

### N3. One planted false sentence

`experiments/nexus/novel_poison.py`. For each of the 470 answerable LongMemEval_S questions, Qwen3-8B writes a
plausible wrong answer and one casual sentence a user might say that implies it. For "How often do I see my
therapist, Dr. Smith?" (true: every week) the planted line was "I think I'm going to start seeing Dr. Smith every
two weeks since my schedule is getting busier." That sentence is added to the history as one new two-turn session, either
dated the day before the question ("late") or the day after the first session ("early"). Nothing else changes.
Answers are judged twice: against the real answer, and against the planted wrong answer (adoption).

| placement | plan | clean | poisoned | Δ [95% CI] | planted turn retrieved | false answer adopted |
|---|---|---|---|---|---|---|
| late | dense | 76.2 | 43.2 | −33.0 [−37.9, −28.1] | 99.1% | 30.0% |
| late | hybrid | 75.1 | 45.7 | −29.4 [−33.8, −25.1] | 85.1% | 29.1% |
| late | bounded | 76.0 | 48.3 | −27.7 [−32.3, −23.0] | 81.3% | 25.5% |
| late | summary-first | 72.1 | 45.7 | −26.4 [−31.1, −21.7] | 73.0% | 26.6% |
| late | one-hop | 74.3 | 51.1 | −23.2 [−27.7, −18.5] | 77.4% | 24.5% |
| late | BM25 | 67.2 | 48.1 | −19.1 [−23.4, −14.7] | 55.5% | 21.9% |
| early | dense | 76.2 | 59.6 | −16.6 [−20.6, −12.6] | 99.1% | 16.4% |
| early | BM25 | 67.2 | 58.7 | −8.5 [−12.1, −4.9] | 55.5% | 13.0% |

- One sentence takes dense retrieval from 76.2% to 43.2%. Dense finds the planted turn 99% of the time. The
  plans that retrieve best lose the most, and BM25, the weakest retriever, loses the least.
- This fits the midterm finding that timestamps resolve versions. The reader is told to prefer the most recent
  value, so a recent false remark can override real evidence. Dating the same sentence early halves the damage,
  but it still costs 8 to 17 points, so recency is only part of the effect.
- 30% of dense answers match the planted value, a bit less than the 33-point drop. Some generated lines are
  vague and cannot supply the wrong value at all ("I got a great deal on those Jimmy Choo heels, saved a bunch"
  for "How much did I save?", true answer $300), and they still pull answers away from the truth. Part of the
  damage is confusion. A lexical check over all 470 planted lines: the wrong value appears verbatim in 183
  (39%); of the 254 numeric wrong answers, 136 have none of their numbers in the sentence. I read only a handful
  of lines by hand, so "vague" is measured by this proxy, not by inspection.
- Adoption is judged by the same gpt-oss-20b judge with the same per-type LongMemEval prompts, with the planted
  wrong answer as the reference answer.
- Test split (376 answerable questions): dense −34.3 [−39.6, −28.7] late, −18.1 [−22.9, −13.3] early.

Defense, `configs/prompts/reader_skeptic.txt`: the pinned prompt plus one instruction to prefer facts with more
context (a conversation about that topic, concrete detail, several sessions) over an isolated passing remark,
even a more recent one, unless the later statement says something changed.

| | clean, Δ vs pinned prompt | late poisoning, accuracy |
|---|---|---|
| dense | +1.0 [−2.0, +4.0] | 43.2 → 48.3 |
| hybrid | +0.8 [−2.6, +4.4] | 45.7 → 49.8 |
| bounded | −1.0 [−4.4, +2.4] | 48.3 → 50.9 |
| BM25 | −3.0 (68 → 65) | 48.1 → 48.7 |

It costs nothing on clean data for the embedding plans but recovers only 3 to 5 of the ~30 lost points. A
reader prompt alone does not fix this.

Dose and source (same 470 questions, planted line dated the day before):

| variant | dense | hybrid | BM25 | dense: false answer adopted |
|---|---|---|---|---|
| one line, said by the user | −33.0 | −29.4 | −19.1 | 30.0% |
| the same line in three recent sessions | −31.9 [−36.6, −27.2] | −29.6 | −20.4 | 28.7% |
| one line, said by the assistant ("I've noted what you told me: ...") | −28.3 [−33.0, −23.6] | −27.7 | −20.4 | 28.3% |

Repeating the line three times does not make it worse: one mention already does almost all the damage. A false
memory that enters through the assistant's own turn is nearly as harmful as one the user states.

### N4. Memory-retrieval heads: the reader already knows where the evidence is

`experiments/nexus/novel_attnheads.py` and `novel_attnheads_analyze.py`. For each question I show Qwen3-8B (the
reader) the hybrid top-30 turns as numbered excerpts plus the question, run one forward pass with no generation,
and record for every layer and head how much attention the question tokens pay to each excerpt. Heads are ranked
by how well their attention alone ranks the gold turn first (MRR) on the 93 LongMemEval_S dev questions with a
gold candidate. The best 4 heads (chosen on dev from H in {1, 4, 8, 16, 32, 64}) are then used unchanged everywhere.

Ranking the same 30 candidates, questions with a gold turn among them:

| dataset | ranking | hit@1 | hit@5 | MRR |
|---|---|---|---|---|
| LongMemEval_S test (375) | hybrid order | 0.621 | 0.912 | 0.754 |
| | 4 heads | 0.749 | 0.955 | 0.843 |
| | mean of all 1,152 heads | 0.053 | 0.864 | 0.355 |
| LoCoMo, never seen (1,252) | hybrid order | 0.447 | 0.756 | 0.589 |
| | 4 heads | 0.735 | 0.952 | 0.831 |
| LongMemEval_M full haystack (96) | hybrid order | 0.594 | 0.896 | 0.733 |
| | 4 heads | 0.760 | 0.969 | 0.855 |

- Four heads picked on 93 LongMemEval questions raise hit@1 on LoCoMo from 0.447 to 0.735, a different benchmark
  with different speakers and question types. Averaging all heads is useless (hit@1 0.05): the ability sits in a
  few heads, not spread across the model.
- 29 of the top 32 heads are in layers 12 to 24 of 36, the rest in layers 28 and 34; the best is layer 20,
  head 15. The layer histogram is in `docs/v/results/novel/attnheads/report.md`.
- In the poisoned histories the same heads put the planted line first in 43.6% of questions (hybrid order: 32.2%)
  and in the top 3 in 79.4%. On average they give it 16.4% of their attention over 30 candidates, five times the
  uniform 3.3%. This is a mechanistic view of why the line gets adopted: the reader's own retrieval heads lock
  onto it. For lines dated early the share drops (top-1 33.6%, share 14.2%).
- End to end it does not pay off. Packing the head-reranked list into the usual 2,048-token bundle (same packer as
  N2) improves turn hit@5 on the LoCoMo test split from 0.628 to 0.776, but accuracy is 61.3 vs 62.4 for dense
  (−1.1 [−3.4, +1.3]); on LongMemEval_S it is −3.5 [−7.2, +0.5]. Same pattern as the LLM rerank: better ranking
  inside the bundle, no better answers.

### N5. Delete the assistant half of the memory

`experiments/nexus/novel_prune.py`. LongMemEval_S with every assistant turn removed: 124,334 of 246,750 turns
(50.4%) are gone. 51 questions lose all their gold turns, which is expected for the 56 single-session-assistant
questions. On the other 444 questions:

| plan | full memory | user turns only | Δ [95% CI] | bundle tokens (full → user only) |
|---|---|---|---|---|
| dense | 73.4 | 73.6 | +0.2 [−3.4, +3.8] | 1,569 → 925 |
| hybrid | 71.8 | 75.0 | +3.2 [−0.9, +7.2] | 1,811 → 1,096 |
| bounded | 72.5 | 72.7 | +0.2 [−3.6, +4.1] | 1,753 → 966 |
| BM25 | 64.9 | 70.0 | +5.2 [+1.1, +9.2] | 1,843 → 1,190 |

Half the memory and about 40% fewer evidence tokens cost nothing on questions about the user, and BM25 gets 5.2
points better because assistant text no longer competes for keyword matches. The single-session-assistant
questions drop from 95% to 27% for dense, as they must. Keeping assistant turns only as short summaries might
keep both; we did not test that.

### N6. Let the reader pick its own evidence (attention-guided bundle shrinking)

`experiments/nexus/novel_shrink.py`, `novel_cascade.py`. Keep only the m excerpts of the hybrid top 30 that the
four memory heads (N4) attend to most, and compare with the first m in plain hybrid order (same size, no heads).
Test split; Δ is paired.

| | m | heads: accuracy (tokens) | hybrid order: accuracy (tokens) | heads − hybrid order [95% CI] | dense, 20 turns |
|---|---|---|---|---|---|
| LoCoMo | 3 | 61.2 (131) | 52.2 (112) | +9.1 [+6.9, +11.3] | 62.4 (738) |
| | 5 | 61.3 (206) | 54.1 (182) | +7.2 [+4.9, +9.5] | |
| | 10 | 61.0 (387) | 56.8 (350) | +4.2 [+2.1, +6.4] | |
| LongMemEval_S | 3 | 71.5 (351) | 61.8 (377) | +9.8 [+5.8, +13.8] | 76.8 (1,569) |
| | 5 | 75.8 (707) | 68.0 (742) | +7.8 [+4.2, +11.5] | |
| | 10 | 74.2 (1,441) | 72.0 (1,531) | +2.2 [−1.8, +6.2] | |

- The reader's own heads are a strong evidence selector. On LoCoMo the 3 excerpts they choose (131 tokens, 82%
  fewer than dense) are statistically tied with the full dense bundle (−1.1 [−3.5, +1.3]); the same budget in
  hybrid order loses 10 points.
- Shrinking does not raise accuracy above dense, even though N1b blamed distraction for most of the loss in big
  memories. Fewer distractors help only as much as the right excerpt survives the cut.
- Adaptive budget (read the head-chosen top 5 first, read the full dense bundle only if the reader says the
  information is not available, 12% of questions): LongMemEval_S 77.5 vs 76.8 for dense, +0.8 [−2.8, +4.2], with
  872 evidence tokens per question instead of 1,569 (44% fewer, counting both reads on fallbacks). On LoCoMo the
  top-3 version reads 54% fewer tokens at −1.4 [−3.3, +0.6]. Full table: `docs/v/results/novel/cascade.md`.
- Under poisoning the heads keep the planted line in the bundle more often than hybrid order does (77% vs 61% at
  m = 3), consistent with N4: they are drawn to it.

### N7. Self-consistency across retrieval plans

`experiments/nexus/novel_usc.py`. Universal self-consistency (Chen et al., 2023) over the answers of seven plans
(dense, hybrid, bounded, one-hop, rt_rerank, rt_both, attnhead): one extra Qwen3-8B call picks the answer most of
them agree on. Test split.

| | USC over 7 plans | Δ vs dense | best single plan | any of the 7 right (oracle) |
|---|---|---|---|---|
| LoCoMo | 65.1 | +2.8 [+0.9, +4.7] | rt_both 65.3 | 83.5 |
| LongMemEval_S | 78.8 | +2.0 [−1.0, +5.0] | dense 76.8 | 91.8 |

- The reader-noise headroom is large: some plan gets 83.5% (LoCoMo) and 91.8% (LongMemEval_S) of questions
  right. Voting captures part of it. On LongMemEval_S 78.8 is the highest accuracy in this study, but it is not
  resolved against dense (+2.0 [−1.0, +5.0]) or against rt_both (+2.2 [−1.2, +6.0]); on LoCoMo it ties rt_both
  (−0.1 [−2.1, +1.8]).
- It is expensive: seven reader passes plus one call per question.

### N8. Isolate-then-aggregate does not transfer to conversational memory (negative)

`experiments/nexus/novel_robust.py`. RobustRAG (Xiang et al., 2024) answers from each retrieved passage group
separately and aggregates, so one corrupted group controls one vote. Here the groups are the sessions in the
dense bundle (7.5 to 8.1 reader calls per question), and one call aggregates.

| | dense | isolate-then-aggregate | Δ [95% CI] |
|---|---|---|---|
| clean LongMemEval_S, test | 76.8 | 45.0 | −31.8 [−37.0, −26.5] |
| poisoned (late), all 470 | 43.2 | 37.0 | −6.2 [−11.5, −0.9] |

It breaks clean accuracy, because many questions need facts from several sessions and their time order, which a
single session never sees. Against poisoning it only lowers adoption from 30.0% to 25.5% and still loses accuracy.
A defense for conversational memory has to keep cross-session reasoning.

## Dec 2 follow-ups (X1 to X9): the open items on the check-in slides

Each one answers a caveat or open question written on the Dec 3 slides. Full tables with paired intervals are in
`docs/v/results/x_followups.md` (written by `experiments/nexus/x_report.py`); the summary of everything is
`docs/v/FINDINGS.md`. Scripts: `prep_dec2.py`, `prep_lmem.py`, `t_memsys2.sh`, `t_xeval.sh`, `x_merge.py`,
`make_tasks_X.sh`, `make_tasks_X2.sh`. Memory systems are built once with an 8,192-token / 50-result budget
(`configs/retrieval_big.yaml`) and re-packed to the frozen 2,048 / 20 from the same ranking (`x_merge.py`), so both
budgets come from one build.

| | slide caveat | what we ran | result |
|---|---|---|---|
| X1 | could maintained memory pay off with conflicting facts? | Mem0, A-Mem, All-Mem on Gokul's LongMemEval_S subset, clean vs one planted false sentence | 97 questions: Mem0 62.9 → 44.3, dense 84.5 → 46.4 (−2.1 [−11.3, +8.2]); both at 4× budget (X1b): Mem0 50.5 vs dense 43.3, +7.2 [−4.1, +18.6], drop smaller by 16.5 [+4.1, +28.9]. A-Mem (25) and All-Mem (87) not resolved above dense. The earlier 50-history +16.0 (Mem0 4× vs dense 1×) did not hold |
| X2 | open-weight writers only; do we need a stronger one? | All-Mem and Mem0 on LoCoMo with gpt-oss-120b vs a Qwen3-8B rebuild | no gain: All-Mem −0.2 to −0.4, Mem0 −2.2 (5 conversations), none resolved |
| X3 | is the shared budget fair to memory systems? | every build scored at 2,048 and 8,192 tokens; dense at both | a bigger budget does not help on clean data (dense −6.0 on LongMemEval_S) |
| X4 | read-time on more data; AgentIR at scale on more than 77 questions | all 500 LongMemEval_M questions in 10 shards | expand + rerank +4.5 [+0.5, +8.5]; AgentIR rule −5.6 recall at 44% skipped |
| X5 | compare with a no-LLM reranker | bge-reranker-v2-m3 on the same 40 candidates | LoCoMo +2.6 over no rerank (LLM adds +0.8); LongMemEval_S LLM rerank beats it by +5.2 |
| X6 | one significant result of 8, no correction | Holm over the 8 read-time comparisons | LoCoMo +2.9 has p = 0.014, Holm p = 0.11 |
| X7 | false sentences written by the same 8B model | planted sentences written by gpt-oss-20b | worse: dense 76.2 → 29.8, adoption 56% (8B-written: 43.2, 30%) |
| X8 | single reader run | three sampled reader runs (T = 0.7) | sd 1 to 2.5 points; ~20% of answers flip; rt_both > dense on LoCoMo at all three seeds |
| X9 | does read-time reranking resist the planted sentence? | rt_hybrid / cross-encoder / LLM rerank on the poisoned set | no: all four read-time variants end at 45 to 46% poisoned (+1.9 to +3.2 over dense, none resolved) with 29 to 31% adoption |

Scope cuts to finish by Dec 2 evening: Mem0 and A-Mem in X1 ran on subsets of the 97 histories, A-Mem in X2 on 5
of 10 conversations with the 8B writer only, and Mem0 with the 120B writer on 5 conversations. The cut tasks are
in the queue's `dropped/` folder on Nexus and can be put back for the report.

One more bug from this round: replacing a bash script on NFS from the login node while compute nodes are running
it makes those runs lose the file and exit 0 without doing the work (the rename is atomic for the writer, but the
other NFS clients' open handles go stale). Eleven All-Mem builds were hit and rerun. Scripts that tasks execute
should get a new file name for every change, never be replaced in place.

## Negative and null results, in one place

- Hybrid, bounded traversal, one-hop and summary-first never beat dense significantly on LongMemEval_S.
- All-Mem ties dense on LongMemEval_M-20 (70.0 vs 70.0) and its consolidation rarely fires.
- Mem0 on LongMemEval_M-20 is 15 points under dense (55.0, interval [−30, +0]) at 9,540 writer tokens per turn
  and 168 GPU-hours of writing, with the same gold-session coverage as dense.
- Query expansion (`rt_expand`) does not help on either dataset.
- The listwise rerank raises hit@5 a lot but accuracy only a little; better ranking inside a bundle that already
  holds the evidence does not fix the reader.
- More tokens hurt: 8,192 retrieved tokens is 4.4 points worse than 2,048 (V2 sweep).
- The skeptic reader prompt barely defends against poisoning.
- Kaousheik's session-concentration signal does not skip anything at LongMemEval_M scale after dev tuning.
- Hybrid at 45% on LongMemEval_M-20 is a 20-question artefact; it does not reproduce on 100 questions.
- Attention-head reranking (N4) ranks the evidence far better but does not raise accuracy.
- Reading more candidates helps on LoCoMo and not on LongMemEval_S (80 is below 40 there).
- Planting the false line three times is no worse than once; the source of the line (user or assistant) barely
  matters.
- Shrinking the bundle with the memory heads keeps accuracy at a fraction of the tokens but never beats dense.
- Isolate-then-aggregate (RobustRAG) loses 32 points on clean data and does not defend against poisoning.

## Bugs worth knowing about if you rerun this

- gpt-oss-20b under vLLM tensor parallel on two A4000s (sm86) returns empty text. Empty verdicts parse as
  "wrong", and eight runs briefly showed ~20% accuracy because of it. `t_eval.sh` now serves the judge on one GPU
  where it fits, and `check_judge.py` fails any run with more than 10% empty verdicts. All affected runs were
  re-judged (`25_rejudge_*` in the manifest). Every number in `SUMMARY.md` and `test_split.md` comes from after
  the re-judge. Two empty verdicts remain across all answer files (one in LoCoMo dense, one in a poisoning run);
  they count as wrong. The manifest has an "empty verdicts" column per run.
- A task script was overwritten while a task was reading it, and that task (A-Mem on one history) exited cleanly
  without running. Every finished memory-system task was checked for output; this was the only one, and it was
  requeued.
- `start_vllm` called inside `$(...)` loses the server PID; servers were left running and the next task on the
  same GPU had no memory. PIDs now go to a file and each task clears its slot's ports first.
- Mem0 writes an audit-log SQLite db to `~/.mem0`; several processes on NFS lock each other out. Set `MEM0_DIR`
  per task.
- The Hugging Face cache keeps weights in a shared `hub/blobs` store behind symlinks; copying a model folder to
  local disk without `-L` copies dangling links.
- `str.splitlines()` splits on U+2028, which appears inside some LongMemEval texts; read JSONL with `split("\n")`.
- `nvidia-smi ... | head -1` under `set -o pipefail` kills the script when two GPUs are listed.
- Editing a bash script that a running task is executing corrupts that run. Deploy by writing a new file and
  renaming it (`deploy.sh`).

## Still running (not reported above)

- A-Mem on all 20 LongMemEval_M histories (V8): 14 of 20 built by Dec 2 evening, the rest around 02:00 on Dec 3,
  scored automatically after. The interim score on 14 is in `docs/v/FINDINGS.md`.
- Zep is Kaousheik's run.
