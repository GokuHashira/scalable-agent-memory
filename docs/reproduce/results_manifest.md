# Results archive manifest

Archive: `mem27_results_2026-12-03.tar.gz` (released outside git, with `mem27_results_2026-12-03.tar.gz.sha256`).

- Size: 252,508,232 bytes (240.8 MiB); 671 entries (670 files plus `SHA256SUMS`), all under the top directory
  `mem27_results_2026-12-03/`.
- SHA-256: `44328865587cb0a6996844a728263143a3cb7e72bf5b12deeb5c577ced38f096`
- `SHA256SUMS` inside the archive lists a checksum for every archived file (check with `sha256sum -c SHA256SUMS`
  from the extracted top directory).
- Contents: the per-question result files behind every number in `docs/final/`: 44 question-answering runs,
  2 latency runs and 111 stream runs (8 stream datasets), plus the three converted question files. Enough to
  recompute accuracy, recall and the paired bootstrap intervals with the repository's own code, without a GPU.
- Environments: exact package lock files are in `requirements/lock/`.

## Sanitized copies

The archive must not carry node names, job ids, user or account names, or absolute cluster paths. The original
files in `runs/` were not changed; the archived **copies** of these 55 files were sanitized (JSON kept valid):

- every `metrics.json` (44): only the `env` / `run_config` blocks; node hostnames -> `<node>`, Slurm job ids
  -> `<job>`. `per_question`, `aggregate` and `per_type` are byte-for-byte the same values (asserted when the copy
  was written).
- `maintenance.json` of the 9 A-Mem runs (`runs/amem*`): the A-Mem source path under the node's `/tmp`
  (contains a user name) -> `<tmp>/amemenv/...`.
- `runs/latency-locomo/latency.json`, `runs/latency-lme_s/latency.json`: every `SLURM_*` value -> `<job>`,
  hostnames -> `<node>`, the absolute interpreter path in the two failure messages -> `<repo>/.venv/bin/python`,
  the cluster name -> `<cluster>`.

Substitutions: node hostnames (GPU, compute and login nodes, and the university domain) -> `<node>`; values of `SLURM_*` keys and
`job` / `job_id` / `slurm_job_id` keys -> `<job>`; the repository's absolute path -> `<repo>`; other absolute
`/scratch` or `/home` paths -> `<path>`; user names -> `<user>`; Slurm account names -> `<account>`.
No other archived file needed changes; they are copied as is.

Independent check that `metrics.json` is fully derived: for all 44 runs, `mem27.eval.metrics.compute` on the
archived `bundles.jsonl` + `answers.jsonl` + `data/<dataset>/questions.jsonl` reproduces every per-question field
and the aggregates of the original `metrics.json` exactly.

## Included runs

Document names are in `docs/final/`. "fig 1" is the accuracy-vs-cost figure of `scripts/figs/make_figures.py`
(`LOCOMO_ROWS`). The rows "Simple-plan rows" of the LongMemEval_S-100 table in `memory_systems_results.md` are
the 100-question subset (`lme_s_100_ids.txt`) of the full LongMemEval_S runs.

| Run directory | Backs (document: table) | Files |
|---|---|---|
| `runs/gold_locomo` | locomo_results.md (accuracy, by type); accuracy_locomo_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/random_locomo` | locomo_results.md (accuracy, by type); accuracy_locomo_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/dense-locomo-seed0-warm` | locomo_results.md; memory_systems_results.md (reference row); accuracy_locomo_*; retrieval_table_locomo*.md; skip_cascade_locomo_dense.md; fig 1 | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/hybrid-locomo-seed0-warm` | locomo_results.md (reference); accuracy_locomo_*; retrieval_table_locomo*.md; skip_cascade_locomo_hybrid.md; memory_systems_results.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/bm25-locomo-seed0-warm` | locomo_results.md; accuracy_locomo_vs_hybrid.md; retrieval_table_locomo*.md; skip_cascade_locomo_*.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/one_hop-locomo-seed0-warm` | locomo_results.md; accuracy_locomo_vs_hybrid.md; retrieval_table_locomo*.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/bounded-locomo-seed0-warm` | locomo_results.md; accuracy_locomo_vs_hybrid.md; retrieval_table_locomo*.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/summary_first-locomo-seed0-warm` | locomo_results.md; accuracy_locomo_vs_hybrid.md; retrieval_table_locomo*.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/hybrid_rerank-locomo-seed0-warm` | locomo_results.md (controls); accuracy_locomo_controls_vs_hybrid.md; retrieval_table_locomo_with_controls.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/hybrid_mmr-locomo-seed0-warm` | locomo_results.md (controls); accuracy_locomo_controls_vs_hybrid.md; retrieval_table_locomo_with_controls.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/fullhist_locomo_2k` | locomo_results.md (accuracy, by type); accuracy_locomo_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/fullhist_locomo_16k` | locomo_results.md (accuracy, by type); accuracy_locomo_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/fullhist_locomo_all` | locomo_results.md (whole-history baseline); accuracy_locomo_fullhist_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/allmem-locomo` | memory_systems_results.md (LoCoMo); locomo_results.md (All-Mem); accuracy_locomo_allmem_vs_dense.md | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem_k20-locomo` | memory_systems_results.md (LoCoMo); locomo_results.md (All-Mem); accuracy_locomo_allmem_vs_dense.md; fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem-gptoss20b-locomo` | memory_systems_results.md (LoCoMo) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem_k20-gptoss20b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem-qwen32b-locomo` | memory_systems_results.md (LoCoMo) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem_k20-qwen32b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/mem0-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/mem0-gptoss20b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/mem0-qwen32b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/amem-locomo` | memory_systems_results.md (LoCoMo) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem-v2-locomo` | memory_systems_results.md (LoCoMo, repeat run) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem_direct-v2-locomo` | memory_systems_results.md (LoCoMo, direct hits); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem-gptoss20b-locomo` | memory_systems_results.md (LoCoMo) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem_direct-gptoss20b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem-qwen32b-locomo` | memory_systems_results.md (LoCoMo) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem_direct-qwen32b-locomo` | memory_systems_results.md (LoCoMo); fig 1 | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/gold_lme_s` | lme_s_results.md; accuracy_lme_s_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/random_lme_s` | lme_s_results.md; accuracy_lme_s_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/dense-lme_s-seed0-warm` | lme_s_results.md; retrieval_table_lme_s.md; skip_cascade_lme_s_dense.md / skip_cascade_dense.md; memory_systems_results.md (LME_S-100 rows) | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/hybrid-lme_s-seed0-warm` | lme_s_results.md (reference); retrieval_table_lme_s.md; skip_cascade_lme_s_hybrid.md / skip_cascade_hybrid.md; memory_systems_results.md (LME_S-100 rows) | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/bm25-lme_s-seed0-warm` | lme_s_results.md; retrieval_table_lme_s.md; skip_cascade_lme_s_*.md; memory_systems_results.md (LME_S-100 rows) | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/one_hop-lme_s-seed0-warm` | lme_s_results.md; retrieval_table_lme_s.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/bounded-lme_s-seed0-warm` | lme_s_results.md; retrieval_table_lme_s.md; memory_systems_results.md (LME_S-100 rows) | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/summary_first-lme_s-seed0-warm` | lme_s_results.md; retrieval_table_lme_s.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/fullhist_lme_s_2k` | lme_s_results.md; accuracy_lme_s_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/fullhist_lme_s_16k` | lme_s_results.md; accuracy_lme_s_vs_hybrid.md | metrics.json, answers.jsonl, bundles.jsonl |
| `runs/mem0-lme_s_100` | memory_systems_results.md (LongMemEval_S 100) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem-lme_s_100` | memory_systems_results.md (LongMemEval_S 100) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/allmem_k20-lme_s_100` | memory_systems_results.md (LongMemEval_S 100) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json |
| `runs/amem-lme_s_100` | memory_systems_results.md (LongMemEval_S 100) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/amem_direct-lme_s_100` | memory_systems_results.md (LongMemEval_S 100) | metrics.json, answers.jsonl, bundles.jsonl, maintenance.json (maintenance.json path-sanitized) |
| `runs/latency-locomo` | latency_locomo.md (all tables; fig latency) | `raw/*.json` (22 plan × repetition files), `latency.json` (sanitized) |
| `runs/latency-lme_s` | latency_lme_s.md (all tables; fig latency) | `raw/*.json` (23 files), `latency.json` (sanitized) |
| `runs/stream-synth_{10k,10k_s1,10k_s2,50k,100k,100k_s1,100k_s2,1m}/<run>` (111 runs; exactly the `run_dir` entries of `docs/final/stream_results.json`) | stream_results.md (H4 freshness vs work, pooled H4, index health, scaling) and stream_results.json; stream panels of the figures | `maintenance.json`, `freshness.json`, `bundles.jsonl`, `config.resolved.yaml`, `index_health.jsonl` (23 HNSW runs) |
| `data/locomo/questions.jsonl`, `data/lme_s/questions.jsonl`, `data/lme_s_100/questions.jsonl` | gold labels, splits and question types used by metrics | as is |

Per stream dataset: synth_10k 18 runs, synth_10k_s1 18, synth_10k_s2 18, synth_50k 4, synth_100k 18,
synth_100k_s1 14, synth_100k_s2 14, synth_1m 7.

## Excluded, and why

- `runs/_failed`, `runs/_preflight`, `runs/_cache`, `runs/_det_check`, every `stores/` and `partial/` directory:
  not reported results (failed or preflight runs, caches, intermediate state).
- `graphiti-locomo` (an empty earlier attempt). The reported Graphiti run is `graphiti-locomo-t1`, built on another machine
  and scored here.
- Runs not reported in `docs/final/`: `*-lme_s_raw-seed0-warm` (the October conversion, reported in
  `docs/midterm/`), `hybrid_rerank-lme_s-seed0-warm`, `hybrid_mmr-lme_s-seed0-warm`.
- `llm_cache.sqlite` (LLM response caches), `env.json` (host, job id, CPU/GPU), `run_config.json`,
  `config.resolved.yaml` of the question-answering runs, logs: not needed to recompute any number; `env.json`
  carries hostnames.
- Stream runs: `embeddings.npz` (precomputed embeddings, large), `insert_traces.jsonl` and `query_refresh.jsonl`
  (not read by `mem27.retrieval.stream_report`), the per-dataset `stream_report.{json,md}` (superseded by
  `docs/final/stream_results.json`).
- Latency runs: `latency.md` and `env.json` (rendered copy and host details).
- Raw data, notes, indexes and model weights: `data/*/notes.jsonl`, `data/raw`, `data/synth_*`. Consequence: the
  `exposure` block of the stream report (which counts questions in `data/synth_*/updates.jsonl` and
  `questions_stream.jsonl`) and anything that re-runs retrieval cannot be recomputed from the archive alone; the
  ingestion-cost table (`ingest_cost_locomo.md`) is a live measurement with no run directory.

No size-based drop was needed (the archive is far below 1.5 GB), so stream `bundles.jsonl` files are included.

Content scan of the archive for team user names, e-mail domains, Slurm account names, absolute cluster paths,
the cluster name, node names and the Slurm job-id key: file names and tar owner fields have no match (owners are stored as 0:0); file contents have 4 matching lines,
none sensitive: two are LongMemEval_S conversation text in bundles (example shell paths under a
generic home directory, in `bm25-lme_s-seed0-warm` and `fullhist_lme_s_16k`), and two are the Slurm job-id key
name, whose value is `<job>`, in the sanitized `latency.json` files.

## Recompute two tables from the extracted archive

Run from the repository root (branch `gkdev`), with the environment of `requirements/lock/mem27.txt`; no GPU.
`X` is the extracted archive directory.

```bash
tar -xzf mem27_results_2026-12-03.tar.gz -C /path/to/tmp
X=/path/to/tmp/mem27_results_2026-12-03
export OMP_NUM_THREADS=1 PYTHONPATH=src:.

# 1. memory_systems_results.md, LoCoMo table, column "vs dense [95% CI]" and turn recall@20
python -m mem27.eval.bootstrap \
  --runs $X/runs/hybrid-locomo-seed0-warm $X/runs/allmem_k20-locomo $X/runs/allmem_k20-gptoss20b-locomo \
         $X/runs/allmem_k20-qwen32b-locomo $X/runs/mem0-locomo $X/runs/mem0-gptoss20b-locomo \
         $X/runs/mem0-qwen32b-locomo $X/runs/amem-locomo $X/runs/amem-v2-locomo $X/runs/amem_direct-v2-locomo \
         $X/runs/amem-gptoss20b-locomo $X/runs/amem_direct-gptoss20b-locomo $X/runs/amem-qwen32b-locomo \
         $X/runs/amem_direct-qwen32b-locomo \
  --ref $X/runs/dense-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens \
  --split test --no-by-type --out $X/check_memory_systems_locomo
# e.g. mem0-locomo: correct 60.9 vs 62.7, -1.8 [-4.3, 0.8]; turn_recall@20 76.4

# 2. lme_s_results.md, "Answer accuracy (test, 400 questions)" and the by-type table
#    (same rows as docs/final/accuracy_lme_s_vs_hybrid.md)
python -m mem27.eval.bootstrap \
  --runs $X/runs/gold_lme_s $X/runs/bounded-lme_s-seed0-warm $X/runs/dense-lme_s-seed0-warm \
         $X/runs/one_hop-lme_s-seed0-warm $X/runs/summary_first-lme_s-seed0-warm $X/runs/bm25-lme_s-seed0-warm \
         $X/runs/fullhist_lme_s_16k $X/runs/random_lme_s $X/runs/fullhist_lme_s_2k \
  --ref $X/runs/hybrid-lme_s-seed0-warm --metrics correct turn_recall@20 total_tokens \
  --split test --out $X/check_lme_s
# e.g. bm25-lme_s-seed0-warm: correct 66.5 vs 74.8, -8.2 [-12.2, -4.2]

# Optional: regenerate any metrics.json from the per-question files (identical per-question values)
python -m mem27.eval.metrics --run $X/runs/mem0-locomo --data $X/data/locomo --out-name metrics.regen.json
```

Verified on 2026-12-03 from the extracted archive on a CPU node: command 1 for `mem0-locomo` gives accuracy 60.9
against 62.7, −1.8 [−4.3, +0.8], and turn recall@20 76.4, as in `memory_systems_results.md`; command 2 for BM25
gives accuracy 66.5 against 74.8, −8.2 [−12.2, −4.2], as in `lme_s_results.md`.
The same results come out of `metrics.json` regenerated from the per-question files. The latency summaries
(`summary` in `latency.json`) are reproduced exactly from `raw/*.json` with `mem27.retrieval.latency.aggregate`
(failed repetitions have no raw file: LoCoMo one_hop and bounded rep1, LongMemEval_S hybrid rep1).
