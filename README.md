# mem27: Scalable Agent Memory

**Large memory with bounded retrieval and maintenance cost** — CMSC 848N, Fall 2026, Project 27.
Gokulakannan Sakthivel, Kaousheik Jayakumar, Vinayak Gupta.

An assistant's memory can store raw turns and retrieve them, or call an LLM on every stored turn to extract facts,
link notes or build a graph (Mem0, A-Mem, All-Mem, Zep/Graphiti). We ask whether that LLM work pays for itself, how
to route queries cheaply, and what it costs to keep a memory fresh as it grows to a million notes.

## Main findings

LoCoMo, 1,589 test questions, one frozen setup (embedder Qwen3-Embedding-0.6B, reader Qwen3-8B, judge gpt-oss-20b,
2,048-token evidence budget), 95% paired bootstrap intervals against dense retrieval:

| System (writer: Qwen3-8B / gpt-oss-20b / Qwen3-32B) | Accuracy | vs dense | LLM tokens per stored turn |
|---|---|---|---|
| Dense retrieval | 62.7 | — | 0 |
| All-Mem (20-turn budget) | 63.6 / 62.3 / 62.7 | not resolved | about 100 |
| Mem0 | 60.9 / 60.9 / 64.6 | not resolved | about 9,000 |
| A-Mem (direct hits) | 56.5 / 53.6 / 52.3 | lower | 1,900–2,700 |

- **No LLM-maintained memory is resolved above dense retrieval**, at 100–9,000 LLM tokens per stored turn against 0.
- **Routing:** the AgentIR BM25-margin rule skips 53–59% of query encodings but loses 8–10 points of turn recall.
- **Scale:** without an LLM, an update costs about 17 ms from 10K to 1M notes; exact search slows from 17.5 to 151 ms
  per query, HNSW stays near 20 ms. Deferring summary refresh halves maintenance work.

Details and all tables: [`docs/final/`](docs/final/) (start with
[`memory_systems_results.md`](docs/final/memory_systems_results.md)).

## Quick start (CPU, no GPU or model download)

```bash
uv sync
make check                                  # lint, type check, tests
PYTHONPATH=src:. python scripts/demo.py     # pipeline demo in about a minute
```

## Reproduce

[`REPRODUCE.md`](REPRODUCE.md): every table and figure, the command behind it, and how to recompute all of them
without a GPU from the per-question results archive (GitHub release `mem27_results_2026-12-03.tar.gz`). Job
templates: [`cluster/slurm_templates/`](cluster/slurm_templates/README.md). Exact environments: `requirements/lock/`.

## Limitations

Open-weight models up to 32B (the memory-system papers used GPT-4o-class models, so numbers are not comparable);
the question is the retrieval query for every system; one seed, with about 1 point of run-to-run noise; the
LongMemEval_S memory-system comparison uses a 100-question subset; Graphiti is not yet in the results.

## Other commands (midterm, planner)

| Command | What |
|---|---|
| `make fixture` | build the 5,500-note deterministic fixture in `data/fixture/` |
| `make baseline DS=lme_s_raw` | cluster: build indexes, run the six plans, evaluate (midterm setup) |
| `make reproduce DS=lme_s_raw` | rebuild the tables in `docs/midterm/` from `runs/` |
| `make planner-all` | GPU machine: the planner experiments end to end (`run_all.sh`) |

## Layout

`src/mem27/` is the library: `schema.py` holds the shared contract, `retrieval/` the six retrieval plans, links and summaries,
`data/` the dataset converters and synthetic workload, `eval/` the reader, judge and metrics harness, `planner/` the
query planners and their reference retrievers, `reader/` the vLLM reader, and `oracle.py` / `analysis.py` the oracle and
headroom analysis. `allmem/` and `graphiti/` hold the external memory-system baselines.
`scripts/` holds thin CLIs and `scripts/slurm/` the Slurm wrappers. Experiment knobs live in `configs/`. Tests are in
`tests/`, and run outputs go to `runs/<method>-<dataset>-seed<N>-<cold|warm>/`, which is git-ignored.

## Workstream V on Nexus (Dec 2026)

Runs on UMIACS Nexus, LongMemEval_M, the memory-poisoning and read-time experiments, and all of their
results: see [`docs/v/FINDINGS.md`](docs/v/FINDINGS.md); result tables are in `docs/v/results/` and the cluster
scripts in `experiments/nexus/`.
