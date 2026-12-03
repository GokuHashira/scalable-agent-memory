# Reproducing the results of `mem27` (CMSC 848N Project 27)

"Large Memory with Bounded Retrieval and Maintenance Cost". This file maps every results document in
`docs/final/` to the run directories behind it, the job or command that produced those directories, and the
command that turns them into the table. Companion documents:

- `docs/reproduce/provenance.md`: datasets, checksums, splits, synthetic streams, model revisions, third-party
  systems.
- `docs/reproduce/compute.md`: hardware, wall time and GPU hours per experiment, service units, operational
  lessons for rerunning.
- `docs/reproduce/results_manifest.md`: contents of the released results archive.
- `docs/reproduce/demo.md`: a CPU-only demo (`PYTHONPATH=src:. python scripts/demo.py`).

All paths below are relative to the repository root. Commands that start with `python -m mem27...` or
`python scripts/...` are run with `PYTHONPATH=src:.` in the repository environment (`mem27`, see Setup).

## Pipeline

```
data/<ds>/notes.jsonl + questions.jsonl
   │
   ├─ retrieval plans (bm25, dense, hybrid, summary_first, one_hop, bounded; controls)
   │     indexes in data/<ds>/index ──> runs/<plan>-<ds>-seed0-warm/bundles.jsonl
   ├─ retriever-free baselines (gold, random, recent-K tokens, whole history)
   │     ──> runs/gold_<ds>, runs/random_<ds>, runs/fullhist_<ds>_*/bundles.jsonl
   └─ LLM-maintained memory systems (All-Mem, Mem0, A-Mem), whole histories ingested turn by turn
         ──> runs/<system>[-<writer tag>]-<ds>/bundles.jsonl + maintenance.json (cost per ingested turn)
   │
   ▼
shared reader (Qwen3-8B)   ──> answers.jsonl          (mem27.eval.reader.run_reader)
shared judge (gpt-oss-20b) ──> verdicts in answers.jsonl, then metrics.json   (scripts/eval_runs.py)
   │
   ▼
paired bootstrap tables     ──> docs/final/accuracy_*.{md,csv}   (python -m mem27.eval.bootstrap)
```

Every system stops at retrieval and writes the same `bundles.jsonl` contract; the same reader and judge score
every row, so differences between rows come from the evidence only.

## Frozen setup (stated once, used everywhere)

| Component | Setting |
|---|---|
| Embedder | `Qwen/Qwen3-Embedding-0.6B`, fp16, query instruction prefix in `configs/retrieval.yaml` |
| Reader | `Qwen/Qwen3-8B`, non-thinking, greedy; prompt `configs/prompts/reader_locomo.txt` (LoCoMo) or `configs/prompts/reader.txt` (LongMemEval_S) |
| Judge | `openai/gpt-oss-20b`, LongMemEval judge prompts `configs/prompts/judge.txt` |
| Memory-system writer | `Qwen/Qwen3-8B` by default; sensitivity runs with `openai/gpt-oss-20b` and `Qwen/Qwen3-32B`; writer temperature 0 (Graphiti attempt: 1.0, not reported) |
| Retrieval budget | 2,048 retrieved tokens (cl100k) and at most 20 results (`configs/retrieval.yaml`) |
| Controls | cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` over hybrid's top 50; MMR λ = 0.7 over the top 50 |
| Splits | LoCoMo: 397 dev / 1,589 test questions; LongMemEval_S: 100 dev / 400 test; LongMemEval_S subset for memory systems: 100 test questions (`docs/final/lme_s_100_ids.txt`). Accuracy is reported on test. |
| Statistics | paired bootstrap over questions, 10,000 resamples, seed 0, 95% percentile intervals, ±2-point equivalence margin (`mem27.eval.bootstrap`) |
| Serving | vLLM 0.11.0 on one NVIDIA H100 80 GB per job |

Exact model revisions, dataset checksums and third-party versions are in `docs/reproduce/provenance.md`.

## Setup

1. **Cluster jobs.** Every GPU result was produced by a Slurm job in `cluster/slurm_templates/`. Read
   `cluster/slurm_templates/README.md` first: copy the templates to `scripts/slurm/` (git-ignored), replace
   `YOUR_SLURM_ACCOUNT` and `YOUR_EMAIL` with `<your account>` and your address, export `SCRATCH_ROOT`
   (a project directory on fast storage that contains the repository), and `source scripts/slurm/zaratan_env.sh`.
   All `sbatch` commands below are run from the repository root.
2. **Environments.** Five Python environments, pinned by lock files:
   `requirements/lock/mem27.txt` (the repository `.venv`: retrieval, evaluation, figures),
   `requirements/lock/vllm.txt` (serving), `requirements/lock/memsys.txt` (Mem0),
   `requirements/lock/amem.txt` (A-Mem), `requirements/lock/graphiti.txt` (Graphiti, not reported).
   The `build_local_*.sh` templates build the serving and memory-system environments and pack them into
   archives that jobs unpack onto node-local disk (see `docs/reproduce/compute.md` for why).
3. **Models.** Download into `$SCRATCH_ROOT/.cache/huggingface` on a machine with internet access, at the
   revisions in `docs/reproduce/provenance.md`: `Qwen/Qwen3-Embedding-0.6B`, `Qwen/Qwen3-8B`,
   `openai/gpt-oss-20b`, `cross-encoder/ms-marco-MiniLM-L-6-v2`, and optionally `Qwen/Qwen3-32B`
   (32B-writer rows only). Jobs run with `HF_HUB_OFFLINE=1`. gpt-oss-20b also needs the tiktoken vocabulary
   files (`o200k_base.tiktoken`, `cl100k_base.tiktoken`) in `$SCRATCH_ROOT/.cache/tiktoken_encodings`.
4. **Data.** Build `data/locomo`, `data/lme_s`, `data/lme_s_100` and the synthetic streams as described in
   `docs/reproduce/provenance.md`, and check the checksums there.
5. **CPU test first.** Each GPU job has a `test_*_cpu.sh` pre-submission test (see the templates README).

Some jobs write their tables straight into `docs/final/` (`dataset_gpu.sbatch`, `ingest_cost_gpu.sbatch`).
To compare a rerun against the committed files, run them on a separate checkout or copy `docs/final/` first.

---

## `docs/final/retrieval_table_locomo.md`, `retrieval_table_lme_s.md`, `skip_cascade_locomo_*`, `skip_cascade_lme_s_*`

Indexes, the six retrieval plans, the recall table and the encoder-skipping (AgentIR margin rule) tables, in one
Python process per dataset.

- **Runs:** `runs/{bm25,dense,hybrid,summary_first,one_hop,bounded}-locomo-seed0-warm`,
  `runs/{...}-lme_s-seed0-warm`.
- **Job:** `sbatch scripts/slurm/dataset_gpu.sbatch locomo` and `sbatch scripts/slurm/dataset_gpu.sbatch lme_s`,
  which run
  ```bash
  python scripts/run_dataset.py --dataset data/<ds> --encoder model \
    --runs-dir runs --out-prefix docs/final --split-from data/<ds>/questions.jsonl
  ```
  This writes the run directories, `docs/final/retrieval_table_<ds>.md` and
  `docs/final/skip_cascade_<ds>_{dense,hybrid}.{md,json}`.
- **Recompute the cascade tables from runs** (no GPU; verified to reproduce the committed files):
  ```bash
  python scripts/skip_cascade.py --cheap runs/bm25-locomo-seed0-warm --full runs/dense-locomo-seed0-warm \
    --questions data/locomo/questions.jsonl --split-from data/locomo/questions.jsonl --out <prefix>
  ```
  (replace `dense` by `hybrid`, and `locomo` by `lme_s`, for the other three).
- **Check:** LoCoMo turn recall@20, 1,540 questions: BM25 0.583, dense 0.746, hybrid 0.754. LongMemEval_S,
  470 questions: dense 0.947, BM25 0.752. AgentIR rule (margin ≥ 0.1) against dense: skips 59.1% of encodings
  and loses 0.095 turn recall@20 on LoCoMo; skips 53.2% and loses 0.078 on LongMemEval_S.

## `docs/final/skip_cascade_dense.md`, `skip_cascade_hybrid.md`

The same AgentIR analysis on the earlier raw LongMemEval_S conversion (`scripts/convert_lme_s.py`,
`data/lme_s_raw`), kept for continuity.

- **Runs:** `runs/{bm25,dense,hybrid}-lme_s_raw-seed0-warm`. These directories were named
  `*-lme_s-seed0-warm` when the tables were written and were renamed afterwards, so the table headers show the
  old names.
- **Command** (no GPU; verified to reproduce the table apart from the run names in the header):
  ```bash
  python scripts/skip_cascade.py --cheap runs/bm25-lme_s_raw-seed0-warm --full runs/dense-lme_s_raw-seed0-warm \
    --questions data/lme_s_raw/questions.jsonl --out <prefix>
  ```
- **Check:** AgentIR rule skips 53.2% and loses 0.078 [−0.103, −0.053] turn recall@20 against dense; an oracle
  could skip 71.5%.
- The run directories themselves were produced in October with the separate CLIs (`scripts/build_indexes.py`,
  `scripts/run_plan.py`); the exact October invocations are not recorded in this repository.

## `docs/final/locomo_results.md` and `accuracy_locomo_*.md|csv`

### Retrieval plans and retriever-free baselines

- **Runs:** the six plan runs above, plus `runs/gold_locomo`, `runs/random_locomo`, `runs/fullhist_locomo_2k`,
  `runs/fullhist_locomo_16k` and `runs/fullhist_locomo_all`.
- **Baseline bundles** (CPU, seconds):
  ```bash
  python scripts/gold_bundles.py --data data/locomo --tag locomo
  ```
  writes `runs/gold_locomo`, `runs/random_locomo` (seed 0), `runs/fullhist_locomo_2k`, `runs/fullhist_locomo_16k`.
  The whole-history bundle `runs/fullhist_locomo_all` (cap 32,768 tokens, so nothing is truncated) was built by a
  short helper that is **not in the repository**. It calls `scripts.gold_bundles.fullhist(question, NoteIndex,
  32768, "fullhist_all")` once per history, copies the bundle to every question of that history and writes the run
  with `scripts.gold_bundles.write_run`; its `run_config.json` records `{"kind": "fullhist_all", "cap": 32768}`.
- **Reader and judge:**
  ```bash
  sbatch scripts/slurm/eval_gpu.sbatch locomo configs/prompts/reader_locomo.txt test '' \
    runs/bm25-locomo-seed0-warm runs/dense-locomo-seed0-warm runs/hybrid-locomo-seed0-warm \
    runs/summary_first-locomo-seed0-warm runs/one_hop-locomo-seed0-warm runs/bounded-locomo-seed0-warm \
    runs/gold_locomo runs/random_locomo runs/fullhist_locomo_2k runs/fullhist_locomo_16k
  sbatch scripts/slurm/eval_gpu.sbatch locomo configs/prompts/reader_locomo.txt test '' runs/fullhist_locomo_all
  ```
  The job runs `mem27.eval.reader.run_reader(run, data, READER_URL, prompt, split="test",
  out_name="answers.jsonl", cache="runs/_cache/reader.pinned.<run>.sqlite", reuse=True)` for every run, then
  ```bash
  python scripts/eval_runs.py --runs <run dirs> --data data/locomo --prompt configs/prompts/reader_locomo.txt \
    --split test --tag '' --skip-reader --reader-endpoint "$READER_URL" --judge-endpoint "$JUDGE_URL" \
    --j2-endpoint '' --cache-tag pinned
  ```
  which judges every answer and writes `metrics.json`. In the original runs the first command was split into a
  reader job and a judge-only job (`judge_gpu.sbatch`, same arguments) after a judge start-up failure; the
  outputs are the same.
- **Tables** (CPU; each verified to reproduce the committed `.md` byte for byte):
  ```bash
  python -m mem27.eval.bootstrap --runs runs/gold_locomo runs/one_hop-locomo-seed0-warm \
    runs/dense-locomo-seed0-warm runs/bounded-locomo-seed0-warm runs/bm25-locomo-seed0-warm runs/allmem-locomo \
    runs/fullhist_locomo_16k runs/summary_first-locomo-seed0-warm runs/fullhist_locomo_2k runs/random_locomo \
    --ref runs/hybrid-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens --split test \
    --out docs/final/accuracy_locomo_vs_hybrid
  python -m mem27.eval.bootstrap --runs runs/fullhist_locomo_all runs/dense-locomo-seed0-warm \
    --ref runs/hybrid-locomo-seed0-warm --metrics correct total_tokens --no-by-type --split test \
    --out docs/final/accuracy_locomo_fullhist_vs_hybrid
  ```
- **Per-type table** in `locomo_results.md`: no script in the repository writes it. Each cell is
  `per_type["test"][<type>]["correct"]` from the run's `metrics.json`; the "answerable only" column is the mean of
  `correct` over the run's `per_question` rows with `split == "test"` and `abstention == false` (1,232 questions).
  Both were checked against the table for dense, All-Mem (20 turns) and the whole history.
- **Check:** hybrid 61.5; dense 62.7, +1.2 [−1.1, +3.6] vs hybrid; gold evidence 76.9; whole history 58.0,
  −3.5 [−6.2, −0.8] vs hybrid at 20,752 tokens.

### Controls (reranker, MMR)

- **Runs:** `runs/hybrid_rerank-locomo-seed0-warm`, `runs/hybrid_mmr-locomo-seed0-warm`.
- **Jobs:** `sbatch scripts/slurm/controls_gpu.sbatch locomo` (runs
  `python scripts/run_controls.py --dataset data/locomo --encoder model --reranker model` from the persisted
  hybrid indexes), then `sbatch scripts/slurm/eval_gpu.sbatch locomo configs/prompts/reader_locomo.txt test ''
  runs/hybrid_rerank-locomo-seed0-warm runs/hybrid_mmr-locomo-seed0-warm`.
- **Tables:**
  ```bash
  python -m mem27.eval.bootstrap --runs runs/hybrid_rerank-locomo-seed0-warm runs/hybrid_mmr-locomo-seed0-warm \
    --ref runs/hybrid-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens --no-by-type --split test \
    --out docs/final/accuracy_locomo_controls_vs_hybrid
  python scripts/evaluate.py --runs 'runs/*-locomo-seed0-warm' --questions data/locomo/questions.jsonl \
    --table docs/final/retrieval_table_locomo_with_controls.md
  ```
  The second command is the tool that wrote `retrieval_table_locomo_with_controls.md` (it also writes
  `retrieval_metrics.json` into each run directory; it no longer touches `metrics.json`). That table was not
  re-verified for this document.
- **Check:** reranker 63.2, +1.8 [−0.5, +4.0] accuracy and +5.2 [+3.8, +6.6] turn recall@20 vs hybrid;
  MMR 63.3, +1.8 [−0.4, +4.2].

### All-Mem against dense, and maintenance cost

- **All-Mem runs and table:** see the memory-systems section; the table command is
  ```bash
  python -m mem27.eval.bootstrap --runs runs/allmem-locomo runs/allmem_k20-locomo runs/hybrid-locomo-seed0-warm \
    --ref runs/dense-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens --no-by-type --split test \
    --out docs/final/accuracy_locomo_allmem_vs_dense
  ```
- **Maintenance cost** rows come from `docs/final/ingest_cost_locomo.md` (next section) and from
  `runs/allmem-locomo/maintenance.json` (`per_turn`).
- **Check:** All-Mem paper setting 58.9, −3.8 [−5.9, −1.8] vs dense; budget-matched 63.6, +0.9 [−0.6, +2.3].

## `docs/final/ingest_cost_locomo.md|json`

Simple-plan maintenance cost per ingested turn (no LLM).

- **Job:** `sbatch scripts/slurm/ingest_cost_gpu.sbatch locomo R0 R1 R2`, which runs
  ```bash
  python scripts/ingest_cost.py --dataset data/locomo --encoder model --policies R0 R1 R2 \
    --out docs/final/ingest_cost_locomo
  ```
  (writes the `.md` and `.json` directly; pass another `--out` to compare).
- **Check:** R0 eager 49.31 ms per turn with 2.00 embedded texts; R1 lazy 19.15 ms with 1.05; R2 batched
  22.41 ms with 1.05.
- Millisecond figures are timings on the GPU node and vary with hardware and load.

## `docs/final/lme_s_results.md` and `accuracy_lme_s_vs_hybrid.md|csv`

- **Runs:** `runs/{bm25,dense,hybrid,summary_first,one_hop,bounded}-lme_s-seed0-warm`, `runs/gold_lme_s`,
  `runs/random_lme_s`, `runs/fullhist_lme_s_2k`, `runs/fullhist_lme_s_16k`.
- **Jobs:** `sbatch scripts/slurm/dataset_gpu.sbatch lme_s`; baseline bundles with
  `python scripts/gold_bundles.py --data data/lme_s --tag lme_s`; then
  ```bash
  sbatch scripts/slurm/eval_gpu.sbatch lme_s configs/prompts/reader.txt test '' \
    runs/bm25-lme_s-seed0-warm runs/dense-lme_s-seed0-warm runs/hybrid-lme_s-seed0-warm \
    runs/summary_first-lme_s-seed0-warm runs/one_hop-lme_s-seed0-warm runs/bounded-lme_s-seed0-warm \
    runs/gold_lme_s runs/random_lme_s runs/fullhist_lme_s_2k runs/fullhist_lme_s_16k
  ```
- **Table** (verified byte for byte):
  ```bash
  python -m mem27.eval.bootstrap --runs runs/gold_lme_s runs/bounded-lme_s-seed0-warm runs/dense-lme_s-seed0-warm \
    runs/one_hop-lme_s-seed0-warm runs/summary_first-lme_s-seed0-warm runs/bm25-lme_s-seed0-warm \
    runs/fullhist_lme_s_16k runs/random_lme_s runs/fullhist_lme_s_2k \
    --ref runs/hybrid-lme_s-seed0-warm --metrics correct turn_recall@20 total_tokens --split test \
    --out docs/final/accuracy_lme_s_vs_hybrid
  ```
- **Per-type table:** per-type cells are `per_type["test"][<type>]["correct"]` from `metrics.json`; the
  abstention column is the mean of `correct` over test questions with `abstention == true` (24 questions).
  No committed script writes this table.
- **Retrieval table** in the document is `docs/final/retrieval_table_lme_s.md` (from `dataset_gpu.sbatch`).
- **Controls on LongMemEval_S** (`runs/hybrid_rerank-lme_s-seed0-warm`, `runs/hybrid_mmr-lme_s-seed0-warm`, from
  `controls_gpu.sbatch lme_s` and `eval_gpu.sbatch`) exist but are not in any `docs/final/` table.
- **Check:** hybrid 74.8; dense 76.2, +1.5 [−2.5, +5.5]; gold 83.8, +9.0 [+4.8, +13.2]; BM25 66.5,
  −8.2 [−12.2, −4.2].

## `docs/final/memory_systems_results.md`

Every memory system ingests whole histories turn by turn through an OpenAI-compatible writer served in the same
job, writes `bundles.jsonl` and `maintenance.json`, then the same job runs the reader and the judge.
`WRITER` is `reader` (Qwen3-8B), `judge` (gpt-oss-20b) or `writer32` (Qwen3-32B, served alone, then swapped
for the reader and judge). Pass optional settings in the environment and use `sbatch --export=ALL`; never put a
value containing a comma into `--export` (sbatch splits it).

| Rows | Run directories | Job |
|---|---|---|
| All-Mem, Qwen3-8B, LoCoMo | `runs/allmem-locomo`, `runs/allmem_k20-locomo` | `sbatch scripts/slurm/allmem_gpu.sbatch locomo reader test configs/prompts/reader_locomo.txt` |
| All-Mem, gpt-oss-20b | `runs/allmem-gptoss20b-locomo`, `runs/allmem_k20-gptoss20b-locomo` | `RUN_TAG=gptoss20b sbatch --export=ALL scripts/slurm/allmem_gpu.sbatch locomo judge test configs/prompts/reader_locomo.txt` |
| All-Mem, Qwen3-32B | `runs/allmem-qwen32b-locomo`, `runs/allmem_k20-qwen32b-locomo` | `RUN_TAG=qwen32b sbatch --export=ALL scripts/slurm/allmem_gpu.sbatch locomo writer32 test configs/prompts/reader_locomo.txt` |
| Mem0, Qwen3-8B | `runs/mem0-locomo` | `sbatch scripts/slurm/mem0_gpu.sbatch locomo reader test configs/prompts/reader_locomo.txt` |
| Mem0, gpt-oss-20b | `runs/mem0-gptoss20b-locomo` | `RUN_TAG=gptoss20b sbatch --export=ALL scripts/slurm/mem0_gpu.sbatch locomo judge test configs/prompts/reader_locomo.txt` |
| Mem0, Qwen3-32B | `runs/mem0-qwen32b-locomo` | `RUN_TAG=qwen32b WRITER32_GPU_FRACTION=0.94 MEM0_CONCURRENCY=3 sbatch --export=ALL --time=16:00:00 scripts/slurm/mem0_gpu.sbatch locomo writer32 test configs/prompts/reader_locomo.txt` |
| A-Mem, Qwen3-8B (first run) | `runs/amem-locomo` (its direct-hits variant was not written) | `AMEM_ARGS="--temperature 0" sbatch --export=ALL scripts/slurm/amem_gpu.sbatch locomo reader test configs/prompts/reader_locomo.txt paper` |
| A-Mem, Qwen3-8B (repeat, with direct hits) | `runs/amem-v2-locomo`, `runs/amem_direct-v2-locomo` | same with `RUN_TAG=v2` |
| A-Mem, gpt-oss-20b | `runs/amem-gptoss20b-locomo`, `runs/amem_direct-gptoss20b-locomo` | `RUN_TAG=gptoss20b AMEM_ARGS="--temperature 0" sbatch --export=ALL scripts/slurm/amem_gpu.sbatch locomo judge test configs/prompts/reader_locomo.txt paper` |
| A-Mem, Qwen3-32B | `runs/amem-qwen32b-locomo`, `runs/amem_direct-qwen32b-locomo` | `RUN_TAG=qwen32b WRITER32_GPU_FRACTION=0.94 AMEM_ARGS="--temperature 0 --concurrency 8" sbatch --export=ALL --time=12:00:00 scripts/slurm/amem_gpu.sbatch locomo writer32 test configs/prompts/reader_locomo.txt paper` |
| All-Mem, LongMemEval_S subset | `runs/allmem-lme_s_100`, `runs/allmem_k20-lme_s_100` | `sbatch scripts/slurm/allmem_gpu.sbatch lme_s_100 reader test configs/prompts/reader.txt` |
| Mem0, subset | `runs/mem0-lme_s_100` | `MEM0_CONCURRENCY=20 sbatch --export=ALL --time=14:00:00 scripts/slurm/mem0_gpu.sbatch lme_s_100 reader test configs/prompts/reader.txt` |
| A-Mem, subset | `runs/amem-lme_s_100`, `runs/amem_direct-lme_s_100` | `AMEM_ARGS="--temperature 0 --concurrency 20" sbatch --export=ALL --time=14:00:00 scripts/slurm/amem_gpu.sbatch lme_s_100 reader test configs/prompts/reader.txt paper` |

What each job runs (read the template for the full script):

- All-Mem: `python scripts/run_allmem_frozen.py --dataset data/<ds> --base-url "$WRITER_URL" --encoder model --out <run>`
  (writes both the 10-turn paper setting and the 20-turn `allmem_k20` bundles).
- Mem0: `<memsys python> scripts/run_mem0_frozen.py --dataset data/<ds> --base-url "$WRITER_URL" --encoder model --concurrency ${MEM0_CONCURRENCY:-10} --out <run>`,
  after an in-job 20-turn preflight (`mem0_preflight.sh`).
- A-Mem: `<amem python> scripts/run_amem_frozen.py --dataset data/<ds> --base-url "$WRITER_URL" --impl paper --encoder model --concurrency 10 --out <run> $AMEM_ARGS`
  (a later `--concurrency` in `AMEM_ARGS` overrides the 10); the direct-hits bundles go to `runs/amem_direct-...`.
- Then `run_reader(...)` over the run directories and `scripts/eval_runs.py ... --skip-reader ... --cache-tag <system>[-<tag>]`
  exactly as in the evaluation job above.

Notes on the history of these runs: the writer temperature for A-Mem was set to 0 (`--temperature 0`; A-Mem's
default is 0.7) so that runs are comparable with the other systems. The concurrency and GPU-share settings in the
table are those recorded in the work log for each run (how the A-Mem concurrency was passed is not recorded;
`AMEM_ARGS` is the template's mechanism); they change wall time, not the method. `runs/allmem-locomo` was first judged through a port clash by another job's identical
judge server and then re-judged from cache by `judge_gpu.sbatch` (same model and settings). The subset data
`data/lme_s_100` comes from `scripts/make_subset.py` (see provenance).

- **Table:** no script assembles this document. Accuracy, turn recall@20 and evidence tokens are the test-split
  means in each run's `metrics.json`; cost columns are `per_turn` in `maintenance.json` (LLM tokens per turn =
  `llm_prompt_tokens_per_turn + llm_completion_tokens_per_turn`; seconds per turn = `build_seconds_per_turn`).
  The "vs dense" intervals come from
  ```bash
  python -m mem27.eval.bootstrap --runs runs/mem0-locomo runs/mem0-gptoss20b-locomo runs/mem0-qwen32b-locomo \
    runs/amem-locomo runs/amem-v2-locomo runs/amem_direct-v2-locomo runs/amem-gptoss20b-locomo \
    runs/amem_direct-gptoss20b-locomo runs/amem-qwen32b-locomo runs/amem_direct-qwen32b-locomo \
    runs/allmem_k20-locomo runs/allmem_k20-gptoss20b-locomo runs/allmem_k20-qwen32b-locomo \
    --ref runs/dense-locomo-seed0-warm --metrics correct turn_recall@20 total_tokens --no-by-type --split test \
    --out <prefix>
  python -m mem27.eval.bootstrap --runs runs/allmem-lme_s_100 runs/allmem_k20-lme_s_100 runs/mem0-lme_s_100 \
    runs/amem-lme_s_100 runs/amem_direct-lme_s_100 \
    --ref runs/dense-lme_s-seed0-warm --metrics correct turn_recall@20 total_tokens --no-by-type --split test \
    --out <prefix>
  ```
  The bootstrap pairs on the question ids both runs share, so the second command compares on the 100 subset
  questions. Writer-to-writer differences (for example Mem0 32B vs 8B, +3.7 [+1.3, +6.0]) use the same command
  with the other run as `--ref`. The simple-plan rows of the subset table are the full LongMemEval_S runs
  restricted to the ids in `docs/final/lme_s_100_ids.txt`. Twelve of these comparisons were recomputed for this
  document and all matched it; the bootstrap output files themselves are not committed.
- **Check:** Mem0 + Qwen3-32B 64.6, +1.9 [−0.7, +4.4] vs dense; A-Mem (authors' retrieval, 8B) 53.2,
  −9.4 [−11.9, −7.0]; Mem0 on the subset 71.0 vs dense 84.0, −13.0 [−23.0, −3.0]; All-Mem budget-matched on the
  subset 82.0, −2.0 [−8.0, +4.0].

**Graphiti is not among the reported results.** An adapter and job template exist (`graphiti_gpu.sbatch`), but
no Graphiti run on the frozen setup finished; a `runs/graphiti-locomo` directory, if present, holds only partial
checkpoints and is not used by any table or figure.

## `docs/final/stream_results.md|json`

Synthetic update streams: refresh policies (H4), HNSW index health (H5) and scaling. No LLM.

- **Data:** `data/synth_10k`, `_s1`, `_s2`, `data/synth_50k`, `data/synth_100k`, `_s1`, `_s2`, `data/synth_1m`
  (generation commands and seeds in provenance).
- **Jobs** (one per dataset; presets are listed in `scripts/stream_matrix.py --help`):
  ```bash
  sbatch scripts/slurm/stream_gpu.sbatch synth_10k                         # h4 version h5
  sbatch scripts/slurm/stream_gpu.sbatch synth_10k_s1
  sbatch scripts/slurm/stream_gpu.sbatch synth_10k_s2
  sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k
  sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k_s1 h4_core version h5
  sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k_s2 h4_core version h5
  sbatch --time=01:15:00 scripts/slurm/stream_gpu.sbatch synth_50k scaling
  STREAM_ARGS="--combo plan=hybrid --combo plan=bounded,ann=hnsw --combo plan=summary_first,policy=R1" \
    sbatch --export=ALL --time=10:00:00 --mem=64G scripts/slurm/stream_gpu.sbatch synth_1m h5
  ```
  Each runs `python scripts/stream_matrix.py --dataset data/<ds> --matrix <presets> --encoder model
  --runs-dir runs/stream-<ds> --report-out runs/stream-<ds>/stream_report --measure-rebuild --resume $STREAM_ARGS`.
  The preset lists for the two repeat-seed 100K jobs are inferred from the run directories they produced
  (`h4_core` plus the version and HNSW runs); check with `python scripts/stream_matrix.py --dataset data/<ds>
  --matrix <presets> --list` before submitting. `STREAM_ARGS` must be exported in the environment as shown:
  inside `--export=...` its commas would split it. The 1M job is resumable (`--resume`).
- **Pooled table** (CPU; verified to reproduce `docs/final/stream_results.md` exactly):
  ```bash
  python scripts/stream_report.py \
    --runs runs/stream-synth_10k/* runs/stream-synth_10k_s1/* runs/stream-synth_10k_s2/* runs/stream-synth_50k/* \
           runs/stream-synth_100k/* runs/stream-synth_100k_s1/* runs/stream-synth_100k_s2/* runs/stream-synth_1m/* \
    --data data/synth_10k data/synth_10k_s1 data/synth_10k_s2 data/synth_50k data/synth_100k data/synth_100k_s1 \
           data/synth_100k_s2 data/synth_1m \
    --out docs/final/stream_results
  ```
- **Check:** summary_first under R1 passes H4 on every seed (pooled: 48.8 ± 0.5% less work at 10K,
  49.8 ± 0.4% at 100K, Freshness@5 within 0.2 points); bounded fails everywhere; dense exact-search retrieval
  p50 17.5 ms at 10K, 31.2 ms at 100K, 151.2 ms at 1M, against 20.5 ms for HNSW at 1M.

## `docs/final/latency_locomo.md`, `latency_lme_s.md`

- **Runs:** `runs/latency-locomo`, `runs/latency-lme_s` (`latency.md`, `latency.json`, `raw/<plan>-rep<k>.json`).
- **Jobs:** `sbatch scripts/slurm/latency_gpu.sbatch locomo` (200 questions, 3 repetitions) and
  `sbatch --time=06:00:00 scripts/slurm/latency_gpu.sbatch lme_s 100`, which run
  ```bash
  python scripts/latency_run.py --dataset data/<ds> --n-questions <N> --repetitions 3 --encoder model \
    --reranker model --out runs/latency-<ds> --exclusive-note "<node sharing note>"
  ```
  The documents are copies of `runs/latency-<ds>/latency.md`. Both jobs ran on a shared (non-exclusive) GPU
  node; a few measurement processes failed on a filesystem error and are reported with two repetitions instead
  of three (stated in each document).
- **Check:** warm p50 on LoCoMo: BM25 0.88 ms, dense 17.43 ms, hybrid + rerank 30.61 ms; LongMemEval_S: dense
  17.49 ms, hybrid + rerank 69.81 ms. Latencies depend on hardware and node load; expect the ordering, not the
  digits, to reproduce.

## `docs/final/lme_s_100_ids.txt`

The 100 question ids of the LongMemEval_S subset used for the memory systems, written by
`python scripts/make_subset.py --dataset data/lme_s --split test --n 100 --seed 0 --out data/lme_s_100`
(identical to `data/lme_s_100/subset_ids.txt`).

## Figures: `docs/final/figs/`

```bash
MPLCONFIGDIR=<writable dir> PYTHONPATH=src:. python scripts/figs/make_figures.py --out docs/final/figs
```
CPU only, seconds. Each figure is written as `.png`, `.svg` and the `.csv` of plotted values. Verified: all
five CSVs regenerate identically from the run directories.

| Figure | Inputs |
|---|---|
| `fig1_accuracy_vs_cost` | `metrics.json` and `maintenance.json` of the LoCoMo runs listed in `LOCOMO_ROWS` in the script (dense, hybrid, BM25, All-Mem 20-turn, Mem0 and A-Mem direct hits, each writer) under `--runs` (default `runs`) |
| `fig2_deferred_work` | `docs/final/stream_results.json` (`--stream`) |
| `fig3_scaling` | `docs/final/stream_results.json` |
| `fig4_routing` | `docs/final/skip_cascade_lme_s_dense.json`, `docs/final/skip_cascade_locomo_dense.json` (`--final`) |
| `fig5_latency` | `runs/latency-locomo/latency.json`, `runs/latency-lme_s/latency.json` |

## Recomputing every table from the released per-question files (no GPU)

The results archive `mem27_results_2026-12-03.tar.gz` (a GitHub release asset; contents listed in
`docs/reproduce/results_manifest.md`) holds the run directories with `bundles.jsonl`, `answers.jsonl` (reader
answers with the judge's verdicts), `metrics.json` and, for memory systems, `maintenance.json`.

1. Download the archive and check its sha256 against the manifest.
2. Extract it from the repository root so that the run directories land under `runs/` (the manifest lists the
   paths it contains). Treat the archive as data: extract it into a fresh checkout and do not execute anything
   from it.
3. Set up the `mem27` environment (`requirements/lock/mem27.txt`; no GPU, no model downloads needed).
4. Run the commands in the sections above with `--out` pointing to a scratch prefix and compare:
   - the five `python -m mem27.eval.bootstrap` commands (`accuracy_locomo_vs_hybrid`,
     `accuracy_locomo_fullhist_vs_hybrid`, `accuracy_locomo_controls_vs_hybrid`, `accuracy_locomo_allmem_vs_dense`,
     `accuracy_lme_s_vs_hybrid`) and the two memory-system bootstrap commands;
   - the `scripts/skip_cascade.py` commands (they need `data/<ds>/questions.jsonl`);
   - `scripts/stream_report.py` (needs the `data/synth_*` directories for its `--data` counts; regenerate them
     with `mem27.data.synth`, which is fast and deterministic);
   - `scripts/figs/make_figures.py`.
   For example: `diff <prefix>.md docs/final/accuracy_locomo_vs_hybrid.md` prints nothing.
5. To recompute `metrics.json` itself from the verdicts in `answers.jsonl` (needs `data/<ds>`, built as in
   provenance):
   ```bash
   python -m mem27.eval.metrics --run runs/<run> --data data/<ds> --out-name metrics.recomputed.json --split test
   ```
   and pass `--metrics-name metrics.recomputed.json` to the bootstrap. Use a new `--out-name`: the default
   overwrites `metrics.json`.

What needs a GPU: building indexes and plan runs (`dataset_gpu`, `controls_gpu`), the reader and judge, every
memory-system ingest, `ingest_cost`, the stream runs and the latency runs.

## Known non-determinism

- **Batched vLLM serving is not bit-reproducible**, even at temperature 0: request batching changes the floating
  point reduction order, so a rerun can change individual answers and verdicts. Two A-Mem runs on LoCoMo with
  identical settings (`runs/amem-locomo`, `runs/amem-v2-locomo`) scored 53.2 and 54.5, a difference of about 1.3
  accuracy points [−0.6, +3.1]. Differences of about a point between rows are within this noise. Reader and judge
  responses are cached under `runs/_cache/`, so rerunning a job with the same cache tag reuses them; delete the
  cache to measure noise.
- Memory-system ingestion with several histories in parallel interleaves writer calls differently on each run.
- Latency and per-update timings are measurements on a shared GPU node and vary with hardware and load.
- Index builds, retrieval plans, bundles, the bootstrap (seed 0), subset selection (seed 0) and the synthetic
  generator (fixed seeds) are deterministic given the same environment.
