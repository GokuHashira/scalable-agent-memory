# Scalable Agent Memory: Large memory with bounded retrieval and maintenance cost

 CMSC 848N, Fall 2026, Project 27.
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
| Graphiti (Zep's engine, Qwen3-8B only) | 56.4 | lower (−6.3 [−8.9, −3.6]) | about 9,400 |

- **No LLM-maintained memory is resolved above dense retrieval**, at 100–9,400 LLM tokens per stored turn against 0,
  also with a 120B writer or a 4× budget.
- **Spending the LLM at question time works better:** query expansion plus reranking adds +2.9 on LoCoMo (not
  significant after correction) and +4.5 [+0.5, +8.5] on LongMemEval questions with million-token histories.
- **One planted false sentence halves accuracy** (77.1 → 42.8 for dense); Mem0 loses less but is not resolved above
  dense once poisoned.
- **Routing:** the AgentIR BM25-margin rule skips 53–59% of query encodings but loses 8–10 points of turn recall.
- **Scale:** without an LLM, an update costs about 17 ms from 10K to 1M notes; exact search slows from 17.5 to 151 ms
  per query, HNSW stays near 20 ms; storage is about 5 KB per note. Deferring summary refresh halves maintenance
  work.

Details and all tables: [`docs/final/`](docs/final/) (start with
[`memory_systems_results.md`](docs/final/memory_systems_results.md)) and, for the second-cluster experiments,
[`docs/studies/README.md`](docs/studies/README.md).

## Setup, tests and demo (CPU only, no GPU or model download)

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                     # dependencies (pyproject.toml; exact pins in requirements/lock/)
make test                                   # 214 automated tests, about 80 s
make check                                  # format, lint and type check
PYTHONPATH=src:. python scripts/demo.py     # repeatable pipeline demo, about a minute
```

The demo builds a small dataset, runs BM25, dense, hybrid and All-Mem (stand-in writer), and prints the evidence
found, recall with intervals and cost per stored turn ([`docs/reproduce/demo.md`](docs/reproduce/demo.md)).

## Configuration and evaluation

- **Configuration:** `configs/` (retrieval budget and plan settings, reader and judge prompts); data sources,
  checksums and model revisions in [`docs/reproduce/provenance.md`](docs/reproduce/provenance.md).
- **Reproduce the main results without a GPU:** download `mem27_results_2026-12-03.tar.gz` from the GitHub release,
  extract it at the repository root, and run the table commands in [`REPRODUCE.md`](REPRODUCE.md); each rebuilt
  table matches `docs/final/` exactly.
- **Rerun from scratch on a GPU cluster:** [`REPRODUCE.md`](REPRODUCE.md) gives the job behind every table and
  figure; job scripts with CPU pre-tests are in [`cluster/slurm_templates/`](cluster/slurm_templates/README.md),
  compute and run times in [`docs/reproduce/compute.md`](docs/reproduce/compute.md).

## Limitations

Open-weight models up to 120B (the memory-system papers used GPT-4o-class models, so numbers are not comparable);
the question is the retrieval query for every system; one seed, with about 1 point of run-to-run noise; the
LongMemEval_S memory-system comparison uses a 100-question subset; Graphiti ran on LoCoMo only, on another machine,
with graphiti-core 0.31.2 and writer temperature 1.0.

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
