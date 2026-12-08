# Reply to Gokul's three requests (Dec 7, 2026)

## 1. A-Mem on LongMemEval_M-20: all 20 histories are done

The last six finished on Dec 3. The 20-history table has been on `main` since PR #11
(`docs/v/results/memsys_lme_m_20.md`), so the 14-history numbers you quoted are out of date. Please undo the
"14 of 20" limitation in Overleaf. The A-Mem line ("55.0 after 15M writer tokens and 16 GPU-hours per history") is
correct as written.

| run | n | accuracy | Δ vs dense [95% CI] | bundle tokens | turn recall@20 | all gold sessions in bundle |
|---|---|---|---|---|---|---|
| dense | 20 | 70.0 (14/20) | | 1,395 | 0.814 | 0.88 |
| A-Mem (linked) | 20 | 55.0 (11/20) | −15.0 [−30.0, +0.0] | 1,851 | 0.598 | 0.71 |
| A-Mem (direct) | 20 | 55.0 (11/20) | −15.0 [−30.0, +0.0] | 1,863 | 0.569 | 0.71 |

- Writer cost: 2.00 LLM calls and 3,092 writer tokens per turn, so 15.0M tokens per history.
- Build time: 322.4 GPU-hours for all 20 histories, which is 16.1 per history.
- Run directories: `amem-lme_m_20` (linked) and `amem_direct-lme_m_20` (direct). Both are in the release bundle
  (item 3).
- The partial runs `amem_p11-*`, `amem_p14-*`, `amem_direct_p11-*` and `amem_direct_p14-*` (11 and 14 histories)
  are superseded. `INDEX.md` in the bundle marks them that way. `RUN_MANIFEST.md` still lists the old 14-history
  state; it was generated before the last six finished.
- Your recall note (linked above direct, the opposite of LoCoMo) still holds on all 20: 0.598 vs 0.569. I haven't
  looked into why.

## 2. How the 4x budget runs were re-packed

It's in `experiments/nexus/x_merge.py`. The config is `configs/retrieval_big.yaml`, which wasn't in the repo and
is now pushed to `vgdev` (`70ce1de`). It's the frozen `configs/retrieval.yaml` with only two values changed:
`budget_tokens: 8192` and `max_results: 50`.

**Memory systems (X1, X1b).**
1. Each system is built and queried once with the 4x config (`t_memsys2.sh`).
2. `x_merge.py` writes two run folders from that single build:
   - `runs/<name>_big/`: the 4x bundles as retrieved;
   - `runs/<name>/`: the same ranked list, cut back to 2,048 tokens / 20 items with `pack_to_budget`.
3. `pack_to_budget` takes items greedily in rank order and stops at the first one that would overflow. So the
   standard-budget bundle is a prefix of the 4x bundle. Nothing is retrieved or re-ranked again.
4. It's the same packer the memory systems use at the standard budget (`mem0_frozen.py`, `amem_frozen.py`,
   `maintained.py`).
5. Each re-packed bundle records where it came from (`trace.repacked_from`) and why it stopped
   (`trace.stop_reason`).

**Dense (X1b, X3).** Dense keeps one `rankings.jsonl`. `scripts/pack_rankings.py` packs it twice: once at the
default budget, and once with `--cap 8192 --max-results 50` (into `runs/<run>_b8192`). See `make_tasks_X.sh`
lines 71–75 and `make_tasks_X3p.sh` lines 20–21.

**A detail that holds for the whole frozen setup, not just these runs.** Dense uses `mem27.eval.packing.pack`,
which keeps a truncated last passage when at least 32 tokens of room are left. The memory systems use
`pack_to_budget`, which stops instead (it only truncates a single oversized top item). Each system is packed the
same way at both budgets, so the 1x-vs-4x comparisons are unaffected.

## 3. Per-question outputs for the release

Built as `v_runs.tar.gz` (311 MB compressed, 311 run folders). I'll send it separately.

- **Coverage:** 257 scored runs from the Nexus results, which is every run that has `answers.jsonl`. That covers
  `docs/v/results/`, X1–X9, the read-time, poisoning and haystack runs, and the reader-seed and second-judge
  variants.
- **Retrieval-only runs:** 54 more, with `bundles.jsonl` only. These are the one-hop, summary-first and bounded
  arms on the haystack, poisoning and LongMemEval_M shard sets; the recall columns of the retrieval tables come from
  them.
- **Contents:** each run folder has `answers*.jsonl`, `bundles.jsonl` and `metrics*.json`. Memory systems also have
  `maintenance.json` (writer cost), which the cost tables need.
- **Left out:** logs, memory stores, rankings and per-pack build folders.
- **`INDEX.md`** at the top lists, for each run: dataset, n, accuracy, the files present, and which repo table or
  script names it.
- **Scrubbing.** I removed the cluster paths and job details before packing:
  - `metrics*.json`: `env.host` is cut to the bare node name, and the job id field is removed;
  - `maintenance.json`: install paths are made relative.

  A grep for cluster paths, hostnames and our names now finds nothing. The only `/home/` hits are inside LongMemEval
  conversation text.
- **Not included:** the derived datasets (`lme_s_poison_late`, the haystack sets, the `lme_m_20` subset and the X1
  packs). The tables only need the answers' judge verdicts and the question types that are already in
  `metrics.json`. If you want the datasets in the release too, tell me and I'll add them.

## Your Overleaf fact-check edits

- **Residual +0.5:** correct. `distraction.json` gives 0.0052 at the full haystack, so my "+0.6" was a rounding
  slip. The identity should read 17.5 = 11.3 + 6.8 − 0.5. I haven't touched `report/main.tex` in the repo, so your
  Overleaf copy is the master until you sync it.
- **"14 of 20" limitation:** this one should come out again (see item 1).
- **The other fixes:** I have no objection to any of them.

## Also changed in the repo

Cluster paths, the Slurm account and my personal folders are out of the tracked files on `vgdev` (`70ce1de`). The
Nexus scripts now read `MEM27_BASE`, `MEM27_BIG`, `CONDA_BASE`, `SLURM_ACCOUNT` and `NEXUS_HOST` from an
untracked `experiments/nexus/site.env`; `site.env.example` is the template.
