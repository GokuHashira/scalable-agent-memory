# Reply to Gokul's review of the Dec 2 push (Dec 2, 2026, night)

Thanks for going through all of it. I took every one of the 17 requests. Everything below is on `vgdev`, and the
Overleaf copy of `main.tex` is updated to match it byte for byte. I also merged `origin/main` into `vgdev` first, so the report now reads your latest
`docs/final/` (32B writers, A-Mem direct hits, latency, 1M stream).

Files changed: `report/main.tex`, `src/mem27/eval/reader.py`, `tests/test_reader_utils.py`,
`docs/v/results/memsys_lme_m_20.md`, `docs/v/results/x_followups.md`, `docs/v/FINDINGS.md`, `experiments/README.md`,
`docs/v/RESPONSE_TO_REVIEW.md`, new `experiments/nexus/make_tasks_X3p.sh`. Line numbers below are for the new
`main.tex`.

## The 17 requests

**1. Graphiti.** Removed. The 0.414 / 0.475 / 5.7-calls sentence is gone from the results, and so is "A Graphiti
(Zep) integration was run at the midterm" in the method. Related work now says "we re-run Mem0, A-Mem and
All-Mem ... We did not run Zep on this setup." Limitations says why we don't report the midterm run: it picked
episodes with gold labels (I confirmed this in `graphiti/run_graphiti_100.py`, `select_episodes_full_gold`, at most
`--max-episodes 10`) and used a different reader and judge. If your Zaratan Graphiti run on the frozen setup
finishes, I'm happy to put it back as a proper row.

**2. AI-use disclosure.** Added a "Use of AI Tools" section before Code and Artifacts. It covers my use (Claude Code
for scripts, cluster runs, result tables and drafting/editing text). There is a `% TODO` comment for you and
Kaousheik to add one sentence each, or to confirm none.

**3. Mem0 at 4x budget vs dense at 1x.** You were right: the +16.0 [+4, +30] row compares Mem0 at 8,192 tokens / 50
results with dense at 2,048 / 20. I ran the missing control tonight: dense at the same 4x budget on the same
poisoned questions (`make_tasks_X3p.sh`, runs `vref_dense_lme_s_poison_late_qwen{,_b8192}`).
The dense 4x eval is still running on Nexus; I'll send the number in the next commit.
The abstract, the poisoning bullet, Table 5 (row renamed "Mem0, 4x budget (dense 1x)") and FINDINGS headline 3 now
say n = 50, give the equal-budget tie (+2.0 [−10, +14]) first, note that these 50 questions are easy for dense
(92% clean), and call it a lead, not a result, because X1 has eight uncorrected contrasts.

**4. "answers more / beats / does not change."** Reworded everywhere to "is not resolved above dense" (abstract,
contributions, Table 1, section 4.2 heading, conclusion). Section 4.2 now has a separate bullet, "Writer size
changes the systems, not the comparison with dense", which gives your +3.7 [+1.3, +6.0] for Mem0 32B over 8B,
A-Mem getting worse with the 32B writer (−4.2 [−6.7, −1.7]), and says the 120B Mem0 run is five of ten
conversations.

**5. "Held-out" / "new data."** Dropped. It now says "the 400 test questions of LongMemEval_M ... the same questions
as in LongMemEval_S with histories about ten times longer, so the haystacks are new to the method but the questions
are not, and this check is outside the corrected family." The same bullet adds the smaller M subsets: 100 questions
+3.0 [−4.0, +10.0], M-20 55.0 vs 70.0. It also adds the LongMemEval_S reader-seed runs (+1.5, +2.5, −3.5, none
resolved), which were missing.

**6. M-20 paragraph.** All-Mem is now "in its paper setting (10 anchors) ties dense (70.0 against 70.0; 65.0 with 20
anchors)". Mem0 is "−15.0 [−30, 0], an interval that reaches zero". The read-time method's 55.0 on the same 20 is
there, with "20 questions do not separate methods". The cause for the three Mem0 misses is softened to "suggests,
without our having inspected those bundles". I have not inspected them; I can do that tomorrow if you think it
matters.

**7. Limitations.** Added the three deviations from the authors' code (question as query, 20 results, writer
temperature 0), the 100-question LME_S subset (easier, 84.0 vs 76.2, resolves only ~15-point gaps), All-Mem
poisoning on 87, and the weakness of the freshness test (about half the stream questions already fresh in the base
corpus, few recent enough for deferral to matter, summary-first freshness under 5% at 100K). The deviations are
also stated once in the method, where the Graphiti sentence used to be.

**8. Refresh and index health.** The deferred-refresh claim is restricted to 10K and 100K (three seeds each), gives
"within about two points" (your R2 b=1000 at 10K, one seed −2.7), gives summary-first freshness (12–16% at 10K,
under 5% at 100K) and the 12 of 212 deferrable questions, and says only lazy refresh ran at 1M. HNSW now gives all
three seeds and the gap to a fresh build (+0.4, −2.5, −1.1 points) and no longer attributes the whole drop to
updates. Table 1 says "Partly" for index health and "on 10K–100K notes ... equal freshness, which is low for
summaries" for lazy refresh.

**9. 53.2 vs 54.5.** Now "53.2 and 54.5 in two runs, against 56.5 for direct hits".

**10. Break-even rates.** Both rates are stated now: 2,300 tokens per question for LoCoMo, and "at the LongMemEval rate
of 3,456 read-time tokens per question" for M. I kept 3,456 for M because that is what `rt_both` actually spent per
LongMemEval question (`readtime_cost.json`). The Table 4 caption now gives both: about 2,300 per LoCoMo question
and 3,456 per LongMemEval question. "199" is now "about 199" (1,986 / 10, all questions).

**11. Routing details.** "all 500" → "the 376 LongMemEval_M test questions with gold turns". Latency now gives your
numbers only: 17.4–17.5 ms dense and 0.9–1.9 ms BM25 at the median, warm, one cluster, so 20% skipping saves about
3 ms (it said 5 ms before because I had mixed in my 28.7 ms). Cost-at-parity now reads: not met on LoCoMo (−3.2 at
30%) or LongMemEval_M (−3.9 at 37%), borderline on LongMemEval_S (−2.6 at 30%, read off the test curve without an
interval). Same in Table 1.

**12. "clearly worse" / "weakest" / "below the retrieval plans".** BM25 is "lower on both datasets" (with −8.2
[−12.2, −4.2] on LME_S). Summary-first is "far lower on LoCoMo but not resolved below hybrid on LongMemEval_S (−3.0
[−7.2, +1.0])". Whole history is "below the four embedding plans", with −3.5 [−6.2, −0.8] vs hybrid and your point
that it ties retrieval on answerable questions (the deficit is adversarial). "Weakest plan" is limited to LoCoMo
in the text and in Table 1.

**13. Tables.** Table 2 caption names ms-marco-MiniLM-L-6-v2 and the row says "MiniLM rerank". Table 4's row is now
"bge-reranker-v2-m3 (no LLM)". Table 3 has 116, 8,865 and 2,676 filled in, plus a new A-Mem gpt-oss-20b row
(53.6, −9.1 [−11.6, −6.7], 2,066 tokens/turn). Random turns on LME_S is 8.5. Table 5's caption says the first three
rows are the 100-question subset (dev + test) and the last row is all 470 answerable questions (dev + test).

**14. 16 vs 17.5.** It now says 84% → 68% on the 100 questions, and "on the 97 of these questions that have gold
sessions the loss is 17.5 points, which we split into 11.3 [3.0, 19.6] distraction, 6.8 coverage and a residual of
+0.6". The split is symmetric (coverage, distraction, residual), which is why 11.3 + 6.8 ≠ 17.5.

**15. `reader.py`.** Each answer row now records `temperature` and `seed` under `reader`, and `_reusable_rows`
compares them. Rows written before this change have neither key and are treated as greedy, seed 0, so existing
greedy `answers.jsonl` files still resume. I added `test_reusable_rows_separates_greedy_and_sampled`. Full suite on
Nexus: 212 passed, 15 skipped. Default behaviour is unchanged.

**16. A-Mem 11 vs 14 of 20.** `memsys_lme_m_20.md` now has the 14 scored histories: A-Mem 42.9% (6 of 14),
−21.4 [−42.9, 0] vs dense on the same 14 (dense 9, All-Mem 9, Mem0 6), and direct hits 50.0% (7 of 14). The cost row
covers 14 histories (3,088 tokens/turn, 15.0M per history, 225.8 GPU-hours). The README and RESPONSE_TO_REVIEW
mentions of "11 histories" are updated. 16 of 20 are built; the last ones finish overnight, and I'll update all
three files then.

**17. Your contributions.** Now: "their runs on LoCoMo with three writer sizes and on the LongMemEval_S subset with
the 8B writer", plus the whole-history and recency baselines and the audit of the midterm baselines. Please edit
it directly if anything is still wrong.

## Your "could not check" list

- **My run directories.** Nexus: `/fs/nexus-projects/megascenesdata/mem27_v/repo/runs/` (every run named in
  `experiments/README.md` and `docs/v/results/RUN_MANIFEST.md`). Zaratan `/scratch/zt1/project/cmsc848n/user/vinayakg/`
  is `drwx--s---`; I'll open group read on it when I'm next logged in there so you can recompute.
- **Midterm routing numbers (+0.070, +0.140, −0.008).** These are from the submitted midterm report's router table
  (oracle +0.070 [+0.045, +0.098] turn hit@5; learned selector and learned-weight fusion both −0.008; +0.140 [0.108, 0.175] QA). Kaousheik's generator is `src/mem27/build_report.py` on `origin/dev`
  (lines 329, 401, 602, 754). They are not under `docs/`.
- **"Five of six memory sizes."** `docs/v/results/review_routing.md`, second table: BM25 margin ahead of session
  concentration on LoCoMo, LongMemEval_S and three of the four LongMemEval_M lengths (session concentration is
  ahead only at 102 sessions). The report now names the six.
- **Graphiti numbers.** Removed, see 1.
- **100-question M set.** All 100 are test-split questions (checked against `data/lme_s/questions.jsonl`; ids in
  `docs/v/results/novel_hay_question_ids.txt`).

## Still open

- A-Mem rows in X1 (poisoning) and X2 (120B writer) are still pending; they were cut to finish by today. They stay
  marked "pending" in `x_followups.md` and are not used in the report.
- The last A-Mem M-20 histories (see 16).
