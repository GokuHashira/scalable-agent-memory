# Reproducing the results

Every table and figure in `docs/final/`, the job that produced it, and the command that rebuilds it. Details:
[provenance](docs/reproduce/provenance.md) (data, checksums, model revisions), [compute](docs/reproduce/compute.md)
(hardware, time, lessons), [results manifest](docs/reproduce/results_manifest.md) (the archive),
[demo](docs/reproduce/demo.md). Run Python with `PYTHONPATH=src:.` from the repository root.

## Fastest check: recompute everything without a GPU

All three files are attached to the [v2.0 release](https://github.com/GokuHashira/scalable-agent-memory/releases/tag/final-2026-12-10)
(tag `final-2026-12-10`), with their SHA-256 in the release notes.

1. Download `mem27_results_2026-12-03.tar.gz` and check its SHA-256 against
   [the manifest](docs/reproduce/results_manifest.md) (`44328865…f096`).
2. Extract it at the repository root without its top folder, so run directories land in `runs/` and question files
   in `data/`: `tar xzf mem27_results_2026-12-03.tar.gz --strip-components=1`. Install `requirements/lock/mem27.txt`
   (or `uv sync --frozen`).
3. Run any table command below with `--out <scratch prefix>` and compare, e.g.
   `diff <prefix>.md docs/final/accuracy_locomo_vs_hybrid.md` prints nothing.
4. For the Graphiti row and `fig1`, extract `graphiti_locomo_t1_run_2026-12-07.tar.gz` into `runs/`:
   `tar xzf graphiti_locomo_t1_run_2026-12-07.tar.gz -C runs` (gives `runs/graphiti-locomo-t1/`).
5. For the studies in `docs/studies/`, download `v_runs_release_2026-12-07.tar.gz`: one folder per run under
   `v_runs/` with `answers*.jsonl`, `bundles.jsonl`, `metrics*.json` and, for memory systems, `maintenance.json`;
   `v_runs/INDEX.md` lists every run with its accuracy and the table that uses it.

Checked from a clean checkout and the release files: the accuracy tables (`accuracy_locomo_vs_hybrid`,
`accuracy_lme_s_vs_hybrid`, `accuracy_locomo_allmem_vs_dense`, `accuracy_locomo_controls_vs_hybrid`),
`skip_cascade_locomo_dense`, `stream_results` and the figure CSVs rebuild byte for byte; the memory-system intervals
and the Graphiti bundles match.

## Frozen setup

Embedder `Qwen/Qwen3-Embedding-0.6B`; reader `Qwen/Qwen3-8B` (non-thinking, greedy, `configs/prompts/`); judge
`openai/gpt-oss-20b`; memory-system writer Qwen3-8B (also gpt-oss-20b and Qwen3-32B); 2,048 retrieved tokens and at
most 20 results; accuracy on the test split (LoCoMo 1,589; LongMemEval_S 400; memory-system subset
`docs/final/lme_s_100_ids.txt`, 100); paired bootstrap, 10,000 resamples, seed 0. Every system writes
`bundles.jsonl`; the same reader and judge score all of them.

## Rerunning from scratch on a GPU cluster

1. Copy `cluster/slurm_templates/` to `scripts/slurm/`, fill the placeholders, `export SCRATCH_ROOT=...` and
   `source scripts/slurm/zaratan_env.sh` ([templates README](cluster/slurm_templates/README.md)).
2. Build the environments (`requirements/lock/`), download the models at the revisions in provenance, and build
   `data/locomo`, `data/lme_s`, `data/lme_s_100` and the synthetic streams as described there.
3. Run each job's CPU pre-test (`test_*_cpu.sh`), then submit from the repository root.

Reader and judge for any run directories (used by every accuracy table):

```bash
sbatch scripts/slurm/eval_gpu.sbatch <ds> configs/prompts/<reader_locomo.txt|reader.txt> test '' <run dirs...>
```

## Tables

| Document | Produced by | Rebuild the table (CPU) |
|---|---|---|
| `retrieval_table_{locomo,lme_s}.md`, `skip_cascade_{locomo,lme_s}_*` | `sbatch scripts/slurm/dataset_gpu.sbatch <ds>` (six plans + routing tables) | `python scripts/skip_cascade.py --cheap runs/bm25-<ds>-seed0-warm --full runs/dense-<ds>-seed0-warm --questions data/<ds>/questions.jsonl --split-from data/<ds>/questions.jsonl --out <prefix>` |
| `skip_cascade_{dense,hybrid}.md` (earlier conversion) | October runs on `data/lme_s_raw` (not in the archive) | same command on those runs; superseded by `skip_cascade_lme_s_*`, which give the same AgentIR result (−0.078 at 53.2% skipped) |
| `accuracy_locomo_vs_hybrid`, `locomo_results.md` | plans above + `python scripts/gold_bundles.py --data data/locomo --tag locomo`, then `eval_gpu` | `python -m mem27.eval.bootstrap --runs <runs> --ref runs/hybrid-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens --split test --out <prefix>` |
| `accuracy_locomo_controls_vs_hybrid` | `sbatch scripts/slurm/controls_gpu.sbatch locomo`, then `eval_gpu` | same, `--runs runs/hybrid_{rerank,mmr}-locomo-seed0-warm --no-by-type` |
| `accuracy_locomo_allmem_vs_dense` | `allmem_gpu.sbatch` (below) | same, `--ref runs/dense-locomo-seed0-warm --no-by-type` |
| `accuracy_lme_s_vs_hybrid`, `lme_s_results.md` | `dataset_gpu.sbatch lme_s` + `gold_bundles.py --data data/lme_s --tag lme_s`, then `eval_gpu` | same, `--ref runs/hybrid-lme_s-seed0-warm` |
| `ingest_cost_locomo` | `sbatch scripts/slurm/ingest_cost_gpu.sbatch locomo R0 R1 R2` | written by the job |
| `memory_systems_results.md` | memory-system jobs (below) | bootstrap with `--ref runs/dense-<ds>-seed0-warm --no-by-type`; costs are `per_turn` in each `maintenance.json` |
| `stream_results.md` | `stream_gpu.sbatch` (below) | generate the eight `data/synth_*` streams first (CPU, commands in [provenance](docs/reproduce/provenance.md#synthetic-update-streams)), then `python scripts/stream_report.py --runs runs/stream-synth_*/* --data data/synth_* --out <prefix>` |
| `latency_{locomo,lme_s}.md` | `sbatch scripts/slurm/latency_gpu.sbatch locomo` and `lme_s 100` | copies of `runs/latency-<ds>/latency.md` |
| `figs/` | — | `python scripts/figs/make_figures.py --out <dir>` |
| report figures 6–12 (`report/fig6_*`…`fig12_*`) | — | `python scripts/figs/make_report_figs.py --runs runs --out <dir> --graphiti runs/graphiti-locomo-t1` |

Per-type and "answerable only" columns in `locomo_results.md` and `lme_s_results.md` come straight from each run's
`metrics.json` (`per_type`, and `per_question` filtered on `split` and `abstention`). The whole-history LoCoMo bundle
(`runs/fullhist_locomo_all`, 32,768-token cap) was built with `scripts.gold_bundles.fullhist` by a helper not in the
repository; it is in the archive.

## Memory-system jobs

`WRITER` is `reader` (Qwen3-8B), `judge` (gpt-oss-20b) or `writer32` (Qwen3-32B). Pass options in the environment
with `sbatch --export=ALL` (never inside `--export=`, which splits at commas). Each job ingests, reads and judges.

| Rows | Command |
|---|---|
| All-Mem, LoCoMo (8B / 20B / 32B) | `[RUN_TAG=gptoss20b\|qwen32b] sbatch --export=ALL scripts/slurm/allmem_gpu.sbatch locomo <reader\|judge\|writer32> test configs/prompts/reader_locomo.txt` |
| Mem0, LoCoMo | same with `mem0_gpu.sbatch`; the 32B run used `WRITER32_GPU_FRACTION=0.94 MEM0_CONCURRENCY=3 --time=16:00:00` |
| A-Mem, LoCoMo | `AMEM_ARGS="--temperature 0" sbatch --export=ALL scripts/slurm/amem_gpu.sbatch locomo <writer> test configs/prompts/reader_locomo.txt paper` (writes `amem-*` and `amem_direct-*`) |
| Graphiti, LoCoMo (`runs/graphiti-locomo-t1`) | see "Graphiti" below |
| LongMemEval_S subset | the same three jobs with `lme_s_100 reader test configs/prompts/reader.txt` (Mem0 and A-Mem with concurrency 20, `--time=14:00:00`) |

## Graphiti

The reported Graphiti row was built on a 4× RTX A6000 machine with graphiti-core 0.31.2 (Kuzu) and writer
temperature 1.0, by the adapter and scripts in `experiments/graphiti_locomo/` (`graphiti_kuzu_frozen.py`; four shards with
`run_graphiti_t1.sh`, one conversation rerun with `run_conv43.sh`; usage in each script's header). It differs from
`src/mem27/baselines/graphiti_frozen.py` (graphiti-core 0.32, Relate), which did not produce a reported number.
The built run (`runs/graphiti-locomo-t1`: bundles as built and as scored, answers, metrics, writer cost) is in
`graphiti_locomo_t1_run_2026-12-07.tar.gz` on the v2.0 release; extract it with `tar xzf … -C runs`. Scoring, from
the repository root:

```bash
cp runs/graphiti-locomo-t1/bundles.jsonl runs/graphiti-locomo-t1/bundles.original.jsonl
python scripts/graphiti_entity_ids.py runs/graphiti-locomo-t1/bundles.original.jsonl \
    runs/graphiti-locomo-t1/bundles.jsonl   # entity ids -> negative indices the reader can parse
sbatch scripts/slurm/eval_gpu.sbatch locomo configs/prompts/reader_locomo.txt test '' runs/graphiti-locomo-t1
```

## Second-cluster studies (`docs/studies/`)

The studies (larger writers, 4× budget, poisoning, haystack, read-time methods, LongMemEval_M) ran on a
second Slurm cluster with the scripts in `experiments/studies/`; its README lists the environment variables
(`NEXUS_ROOT` and others) and the job for each table. The 4× budget runs use `configs/retrieval_big.yaml`
(8,192 tokens, 50 items): each memory system is built once at that budget and `experiments/studies/x_merge.py`
re-packs the same ranking to the standard 2,048 tokens / 20 items; dense is re-packed with
`scripts/pack_rankings.py --cap 8192 --max-results 50`. Per-question outputs for every run are in the second
release file (step 4 above).

## Synthetic stream jobs

```bash
sbatch scripts/slurm/stream_gpu.sbatch synth_10k            # also synth_10k_s1, synth_10k_s2
sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k
sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k_s1 h4_core version h5   # and _s2
sbatch --time=01:15:00 scripts/slurm/stream_gpu.sbatch synth_50k scaling
STREAM_ARGS="--combo plan=hybrid --combo plan=bounded,ann=hnsw --combo plan=summary_first,policy=R1" \
  sbatch --export=ALL --time=10:00:00 --mem=64G scripts/slurm/stream_gpu.sbatch synth_1m h5
```

## Numbers to check

| Result | Expected |
|---|---|
| LoCoMo accuracy: dense / hybrid / gold / whole history | 62.7 / 61.5 / 76.9 / 58.0 |
| Mem0 (8B) vs dense; Mem0 (32B) vs dense | −1.8 [−4.3, +0.8]; +1.9 [−0.7, +4.4] |
| Graphiti vs dense (LoCoMo) | 56.4; −6.3 [−8.9, −3.7] |
| A-Mem on LongMemEval_M-20 (20 histories) vs dense | 55.0 vs 70.0; −15.0 [−30.0, 0.0] |
| LongMemEval_S: BM25 vs hybrid | −8.2 [−12.2, −4.2] |
| AgentIR rule vs dense, turn recall@20 | LoCoMo −0.095 at 59.1% skipped; LongMemEval_S −0.078 at 53.2% |
| Summary-first, lazy refresh vs eager | about 49% less work, freshness within 0.2 points |
| Dense exact-search p50 at 10K / 100K / 1M notes | 17.5 / 31.2 / 151.2 ms |

## Known non-determinism

Batched vLLM serving is not bit-reproducible: two identical A-Mem runs scored 53.2 and 54.5. Treat differences of
about a point as noise. Latencies depend on hardware and load. Indexes, retrieval, bundles, the bootstrap and data
generation are deterministic.
