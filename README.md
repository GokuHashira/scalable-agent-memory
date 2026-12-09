<div align="center">

# Scalable Agent Memory

### Large memory with bounded retrieval and maintenance cost

**CMSC 848N · Fall 2026 · Project 27**<br>
Gokulakannan Sakthivel · Kaousheik Jayakumar · Vinayak Gupta

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
![Tests](https://img.shields.io/badge/tests-215%20passing-2ea44f)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)

[Key results](#key-results) · [Quick start](#quick-start) · [Reproduce](#reproduce-the-results) ·
[Repository layout](#repository-layout) · [Limitations](#limitations)

</div>

---

An assistant's memory can store raw turns and retrieve them, or call an LLM on every stored turn to extract facts,
link notes or build a graph (Mem0, A-Mem, All-Mem, Zep/Graphiti). We ask three questions:

1. Does that LLM work pay for itself in answer accuracy?
2. Can queries be routed cheaply between retrieval plans?
3. What does it cost to keep a memory fresh and fast as it grows to a million notes?

**Summary.** Plain dense retrieval matches every LLM-maintained memory we tested, at zero writer cost. Spending the
LLM when a question arrives (query expansion plus reranking) helps more than spending it on every stored turn.

## Key results

**Setup.** LoCoMo, 1,589 test questions, one frozen configuration for every system: embedder Qwen3-Embedding-0.6B,
reader Qwen3-8B, judge gpt-oss-20b, 2,048-token evidence budget. Differences are 95% paired bootstrap intervals
against dense retrieval.

<p align="center">
  <img src="docs/final/figs/fig1_accuracy_vs_cost.png" width="720"
       alt="LoCoMo answer accuracy against LLM tokens spent per stored turn, for each memory system and writer">
</p>

| System | Accuracy (%)<br><sub>writer Qwen3-8B / gpt-oss-20b / Qwen3-32B</sub> | Points vs dense<br><sub>same writers</sub> | Compared with dense | LLM tokens per stored turn |
|:---|:---:|:---:|:---|---:|
| **Dense retrieval** | **62.7** | — | baseline | **0** |
| All-Mem (20-turn budget) | 63.6 / 62.3 / 62.7 | +0.9 / −0.4 / +0.1 | no significant difference | ~100 |
| Mem0 | 60.9 / 60.9 / 64.6 | −1.8 / −1.8 / +1.9 | no significant difference | ~9,000 |
| A-Mem (direct hits) | 56.5 / 53.6 / 52.3 | −6.2 / −9.1 / −10.4 | significantly lower | 1,900–2,700 |
| Graphiti (Zep's engine) | 56.4 <sub>(Qwen3-8B only)</sub> | −6.3 | significantly lower | ~9,400 |

<sub>**Significant** = the 95% paired bootstrap interval of the difference excludes zero. Example: Mem0 with Qwen3-32B
is +1.9 [−0.7, +4.4], which includes zero, so it is not significantly better than dense. All intervals are in
[`docs/final/memory_systems_results.md`](docs/final/memory_systems_results.md).</sub>

### Findings

| Area | Result |
|:---|:---|
| Write-time LLM memory | No LLM-maintained memory is significantly better than dense retrieval, at 100–9,400 LLM tokens per stored turn against 0, also with a 120B writer or a 4× evidence budget. |
| Question-time LLM | Query expansion plus reranking adds +2.9 on LoCoMo (not significant after correction) and +4.5 [+0.5, +8.5] on LongMemEval questions with million-token histories. |
| Robustness | One planted false sentence halves accuracy (77.1 → 42.8 for dense). Mem0 loses less, but is still not significantly better than dense once poisoned. |
| Routing | The AgentIR BM25-margin rule skips 53–59% of query encodings but loses 8–10 points of turn recall. |
| Scale and freshness | Without an LLM, an update costs about 17 ms from 10K to 1M notes; exact search slows from 17.5 to 151 ms per query while HNSW stays near 20 ms; the embedding matrix takes about 4 KB per note (3.9 GB at 1M notes). Deferring summary refresh halves maintenance work. |

<details>
<summary><b>More figures: scaling and routing</b></summary>
<br>
<p align="center">
  <img src="docs/final/figs/fig3_scaling.png" width="680" alt="Retrieval latency and recall from 10K to 1M notes">
  <br><br>
  <img src="docs/final/figs/fig4_routing.png" width="680" alt="Turn recall against encodings skipped by routing rules">
</p>
</details>

**All tables:** [`docs/final/`](docs/final/) (start with
[`memory_systems_results.md`](docs/final/memory_systems_results.md)); second-cluster studies (larger writers,
4× budget, poisoning, million-token histories) in [`docs/studies/README.md`](docs/studies/README.md).

## Quick start

CPU only: no GPU and no model download. Requires **Python 3.12+** and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                                     # dependencies (pyproject.toml; exact pins in requirements/lock/)
make test                                   # 215 automated tests, about 2 minutes
make check                                  # format, lint and type check
PYTHONPATH=src:. python scripts/demo.py     # repeatable end-to-end demo, about a minute
```

The demo builds a small dataset, runs BM25, dense, hybrid and All-Mem (with a stand-in writer), and prints the
evidence found, recall with intervals, and cost per stored turn
([`docs/reproduce/demo.md`](docs/reproduce/demo.md)).

## Reproduce the results

| Goal | How |
|:---|:---|
| **Recompute every table without a GPU** | Download the per-question outputs from the [latest GitHub release](https://github.com/GokuHashira/scalable-agent-memory/releases/latest), extract them at the repository root, and run the table commands in [`REPRODUCE.md`](REPRODUCE.md). Each rebuilt table matches `docs/final/` exactly. |
| **Rerun from scratch on a GPU cluster** | [`REPRODUCE.md`](REPRODUCE.md) gives the job behind every table and figure; job templates with CPU pre-tests are in [`cluster/slurm_templates/`](cluster/slurm_templates/README.md); hardware and run times in [`docs/reproduce/compute.md`](docs/reproduce/compute.md). |
| **Check configuration and data** | `configs/` (retrieval budget, plan settings, reader and judge prompts); data sources, checksums and model revisions in [`docs/reproduce/provenance.md`](docs/reproduce/provenance.md). |

<details>
<summary><b>Other commands (midterm and planner experiments)</b></summary>

| Command | What it does |
|:---|:---|
| `make fixture` | build the 5,500-note deterministic fixture in `data/fixture/` |
| `make baseline DS=lme_s_raw` | cluster: build indexes, run the six plans, evaluate (midterm setup) |
| `make reproduce DS=lme_s_raw` | rebuild the tables in `docs/midterm/` from `runs/` |
| `make planner-all` | GPU machine: the planner experiments end to end (`run_all.sh`) |

</details>

## Repository layout

```text
src/mem27/
├── schema.py        shared evidence-bundle contract
├── retrieval/       the six retrieval plans, links and summaries
├── baselines/       adapters for the LLM-maintained memories (Mem0, A-Mem, Graphiti)
├── data/            dataset converters and the synthetic update stream
├── eval/            reader, judge and metrics harness (paired bootstrap)
├── planner/         query planners and their reference retrievers
├── reader/          the vLLM reader
└── oracle.py, analysis.py   oracle and headroom analysis
allmem/, graphiti/   external memory-system code used by the baselines
configs/             retrieval, plan, reader and judge settings
scripts/             command-line entry points (figures, tables, demo)
experiments/studies/ scripts for the second-cluster studies
experiments/graphiti_locomo/  adapter and run scripts for the reported Graphiti row
cluster/             Slurm job templates with CPU pre-tests
docs/                final results, studies, reproduction notes, midterm
report/              the written report
tests/               automated tests
```

Run outputs go to `runs/<method>-<dataset>-seed<N>-<cold|warm>/`, which is git-ignored.

## Limitations

- Open-weight models up to 120B; the memory-system papers used GPT-4o-class models, so our numbers are not
  comparable with theirs.
- The question is the retrieval query for every system.
- One seed, with about 1 point of run-to-run noise.
- The LongMemEval_S memory-system comparison uses a 100-question subset.
- Graphiti ran on LoCoMo only, on another machine, with graphiti-core 0.31.2 and writer temperature 1.0.

## License

[MIT](LICENSE)
