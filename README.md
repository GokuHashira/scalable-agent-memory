# mem27: Scalable Agent Memory

**Large memory with bounded retrieval and maintenance cost** — CMSC 848N, Fall 2026, Project 27.
Team: Gokulakannan Sakthivel, Kaousheik Jayakumar, Vinayak Gupta.

An assistant that talks with someone over weeks needs a memory it writes to as the conversation happens and reads
from when a question arrives. One family of systems stores the turns and retrieves them (plain retrieval, no LLM at
write time). Another calls an LLM on every stored turn to extract facts, link notes or build a graph (Mem0, A-Mem,
All-Mem, Zep/Graphiti). This project asks: **does LLM-maintained memory pay for itself?** Alongside it: can a
simple rule route each question to a cheaper retriever without losing accuracy, and how much does it cost to keep a
memory fresh and fast as it grows to a million notes?

## Main findings

On one frozen setup, LoCoMo test split (1,589 questions), 95% paired bootstrap intervals against dense retrieval:

| Evidence source | Writer LLM | Accuracy | vs dense retrieval | LLM tokens per stored turn |
|---|---|---|---|---|
| Dense retrieval | — | 62.7 | — | 0 |
| All-Mem (20-turn budget) | Qwen3-8B / gpt-oss-20b / Qwen3-32B | 63.6 / 62.3 / 62.7 | +0.9 / −0.4 / +0.1, all intervals include 0 | about 100 |
| Mem0 | Qwen3-8B / gpt-oss-20b / Qwen3-32B | 60.9 / 60.9 / 64.6 | −1.8 / −1.8 / +1.9, all intervals include 0 | about 9,000 |
| A-Mem (direct hits) | Qwen3-8B / gpt-oss-20b / Qwen3-32B | 56.5 / 53.6 / 52.3 | −6.2 / −9.1 / −10.4, all below 0 | 1,900–2,700 |

- **No LLM-maintained memory is resolved above dense retrieval**, at 100 to 9,000 LLM tokens per stored turn against
  zero. A larger writer changes what the systems do (All-Mem consolidates more; A-Mem rewrites more and retrieves
  worse; Mem0 improves at 32B over its own 8B run) without putting any of them above dense.
- **Routing:** the AgentIR BM25-margin rule skips 53–59% of query encodings but costs 8–10 points of turn recall on
  LongMemEval_S and LoCoMo; at equal recall only 10–20% can be skipped.
- **Maintenance and scale:** without an LLM, keeping memory current costs about 17 ms per update from 10K to 1M
  notes. Deferring refresh halves the work for summaries and saves nothing for links. Exact dense search grows from
  17.5 ms to 151 ms per query between 10K and 1M notes; HNSW stays near 20 ms.

Full results: [`docs/final/`](docs/final/) — start with
[`memory_systems_results.md`](docs/final/memory_systems_results.md),
[`locomo_results.md`](docs/final/locomo_results.md), [`lme_s_results.md`](docs/final/lme_s_results.md) and
[`stream_results.md`](docs/final/stream_results.md). Figures: [`docs/final/figs/`](docs/final/figs/).

## The frozen setup

Every system stops at retrieval and writes an evidence bundle (`bundles.jsonl`); the same reader and judge score all
of them, so differences come from the evidence, not from different answering models.

| Component | Choice |
|---|---|
| Embedder | `Qwen/Qwen3-Embedding-0.6B` |
| Reader | `Qwen/Qwen3-8B`, non-thinking, greedy, chain-of-note prompt (`configs/prompts/`) |
| Judge | `openai/gpt-oss-20b`, LongMemEval judge prompts |
| Writer inside memory systems | `Qwen/Qwen3-8B`; `openai/gpt-oss-20b` and `Qwen/Qwen3-32B` as stronger-writer checks |
| Evidence budget | 2,048 tokens, at most 20 items |
| Datasets | LoCoMo (10 conversations, 5,882 turns, 1,589 test questions); LongMemEval_S (400 test questions; memory systems on a 100-question stratified subset); synthetic update streams at 10K–1M notes |
| Cost | per stored turn: LLM calls, LLM tokens, texts embedded, seconds |

## Repository layout

| Path | Contents |
|---|---|
| `src/mem27/schema.py` | the shared data contract (notes, questions, bundles) |
| `src/mem27/data/` | dataset converters (LoCoMo, LongMemEval) and the synthetic update stream |
| `src/mem27/retrieval/` | six retrieval plans (BM25, dense, hybrid, summary-first, one-hop, bounded), rerank and MMR controls, the incremental maintenance layer and refresh policies, the AgentIR routing baseline, stream and latency experiments |
| `src/mem27/baselines/` | frozen-setup adapters for All-Mem, Mem0, A-Mem (and Graphiti) with cost accounting |
| `src/mem27/eval/` | reader, judge, metrics and paired bootstrap |
| `src/mem27/planner/` | the query planners and oracle analysis from the midterm |
| `allmem/`, `graphiti/` | All-Mem reimplementation; earlier Graphiti integration |
| `scripts/` | command-line entry points (`run_dataset.py`, `run_*_frozen.py`, `stream_matrix.py`, `latency_run.py`, `eval_runs.py`, `figs/make_figures.py`, …) |
| `cluster/slurm_templates/` | the Slurm job scripts that produced the results, with site-specific values as placeholders |
| `configs/` | retrieval settings and prompts |
| `docs/final/` | result tables and figures for the final report; `docs/midterm/` holds the midterm tables |
| `docs/reproduce/` | provenance, compute, results manifest and demo notes |
| `tests/` | the test suite |

Run outputs go to `runs/` and data to `data/`; both are git-ignored.

## Quick start (laptop, no GPU)

```bash
uv sync                                   # library and dev tools; tests use a stub encoder, no torch needed
make check                                # format check, lint, type check, tests
PYTHONPATH=src:. python scripts/demo.py   # a few-minute CPU demo of the pipeline (see docs/reproduce/demo.md)
```

## Other commands (midterm, planner)

| Command | Where | What |
|---|---|---|
| `make fixture` | laptop | build the 5,500-note deterministic fixture in `data/fixture/` |
| `make check` | laptop | ruff format check, ruff lint, ty, pytest |
| `make baseline DS=lme_s_raw` | cluster | build indexes, run all six plans, evaluate (midterm setup) |
| `make reproduce DS=lme_s_raw` | anywhere | rebuild the tables in `docs/midterm/` from `runs/` |
| `make planner-all` | GPU machine | convert, embed, tune the cascade, run all planners, oracle, timing, report (`run_all.sh`) |
| `make planner-run` / `planner-oracle` / `planner-report` | GPU machine | individual planner steps on `data/lme_s_k` (`source env.sh` first) |

## Reproducing the results

See **[`REPRODUCE.md`](REPRODUCE.md)**: for every table and figure in `docs/final/`, the command that produced it,
its inputs and the numbers to expect. In short:

1. **Without a GPU:** download the per-question results archive (`mem27_results_2026-12-03.tar.gz`, attached to the
   GitHub release; contents in [`docs/reproduce/results_manifest.md`](docs/reproduce/results_manifest.md)), extract it
   into `runs/`, and recompute any table and interval with `mem27.eval.bootstrap` and the report scripts.
2. **From scratch on a GPU cluster:** build the environments (exact versions in `requirements/lock/`), download the
   models at the revisions in [`docs/reproduce/provenance.md`](docs/reproduce/provenance.md), convert the data, and
   submit the jobs in [`cluster/slurm_templates/`](cluster/slurm_templates/README.md), each after its CPU pre-test.
   Expected compute is in [`docs/reproduce/compute.md`](docs/reproduce/compute.md).

Batched GPU serving is not bit-reproducible: two identical runs of the same system differed by about 1.3 accuracy
points, so treat differences of about a point as noise.

## Limitations

Open-weight models up to 32B parameters, not the GPT-4o-class models the memory-system papers used, so our numbers
are not comparable with theirs. The question itself is the retrieval query for every system, with 20 results and
writer temperature 0 (Graphiti: its default 1.0). The LongMemEval memory-system comparison uses a 100-question subset,
which resolves only large gaps. One seed and one reader run per configuration. The synthetic stream contains few
questions about recently changed facts, so it measures maintenance work more than freshness. Graphiti/Zep is not yet
in the reported results.
