# Slurm job templates

These are the job scripts that produced the results in `docs/final/` except the Graphiti row (built with
graphiti-core 0.31.2 and Kuzu via `experiments/graphiti_locomo/` on a separate machine), with every site- and
person-specific value replaced by a placeholder. They were written for a Slurm cluster with H100 GPUs, no internet on compute nodes, and a
network filesystem that is slow for many small files.

## Placeholders to fill in

| Placeholder | Where | Replace with |
|---|---|---|
| `YOUR_SLURM_ACCOUNT` | `#SBATCH --account=` in every job, and `srun --account=` in the CPU-test comments | your Slurm allocation |
| `YOUR_EMAIL` | `#SBATCH --mail-user=` | where Slurm sends job-end and failure mail (or delete the two `--mail-*` lines) |
| `SCRATCH_ROOT` | environment variable, read by `zaratan_env.sh` and the `build_local_*.sh` scripts | a project directory on fast storage that holds the repo, `envs/`, `.cache/` and `tmp/` |

Node exclusions (`#SBATCH --exclude=`) were removed; add your own if some nodes are known to be bad.

## Setup

The jobs expect to live in `scripts/slurm/` (git-ignored) and to be submitted from the repository root:

```bash
cp cluster/slurm_templates/* scripts/slurm/
sed -i 's/YOUR_SLURM_ACCOUNT/<account>/; s/YOUR_EMAIL/<email>/' scripts/slurm/*.sbatch scripts/slurm/*.sh
export SCRATCH_ROOT=<project directory>      # the repo must be inside it
source scripts/slurm/zaratan_env.sh           # sets caches and TMPDIR under SCRATCH_ROOT
```

Environments (built once, on a login node with internet):

| Script | Builds |
|---|---|
| `build_local_env.sh` | the vLLM serving environment and its node-local archive (`envs/vllm_local.tar`) |
| `build_local_memsys.sh` | the Mem0 environment (`envs/memsys_local.tar`) |
| `build_local_amem.sh` | the A-Mem environment (`envs/amem_local.tar`) |
| `build_local_graphiti.sh` | the Graphiti environment (`envs/graphiti_local.tar`) |

Jobs unpack these archives onto node-local disk (`serve_llms.sh`, `memsys_env.sh`, `amem_env.sh`,
`graphiti_env.sh`) instead of importing from the network filesystem. Models (`Qwen/Qwen3-8B`,
`Qwen/Qwen3-Embedding-0.6B`, `openai/gpt-oss-20b`, optionally `Qwen/Qwen3-32B`) must be in
`$SCRATCH_ROOT/.cache/huggingface` before submitting; jobs run with `HF_HUB_OFFLINE=1`.

## Test on a CPU node first

Every GPU job has a CPU pre-submission test (`test_*_cpu.sh`) that runs the same code path with a fake LLM endpoint
or a stub encoder. The command is in the comment at the top of each test, e.g.

```bash
srun --account=<account> --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
     --time=00:30:00 bash scripts/slurm/test_mem0_cpu.sh locomo
```

## Jobs and what they produce

| Job | Usage | Produces |
|---|---|---|
| `dataset_gpu.sbatch` | `sbatch scripts/slurm/dataset_gpu.sbatch DS` | indexes and the six retrieval plans for a dataset |
| `eval_gpu.sbatch` | see header | reader and judge for given run directories |
| `judge_gpu.sbatch` | `sbatch scripts/slurm/judge_gpu.sbatch DS PROMPT SPLIT TAG RUN_DIR...` | judge only |
| `controls_gpu.sbatch` | `sbatch scripts/slurm/controls_gpu.sbatch DS` | hybrid + rerank and hybrid + MMR |
| `allmem_gpu.sbatch` | `sbatch scripts/slurm/allmem_gpu.sbatch DS WRITER SPLIT PROMPT` | All-Mem, both retrieval settings, with cost |
| `mem0_gpu.sbatch` | `sbatch scripts/slurm/mem0_gpu.sbatch DS WRITER SPLIT PROMPT` | Mem0 with cost |
| `amem_gpu.sbatch` | `sbatch scripts/slurm/amem_gpu.sbatch DS WRITER SPLIT PROMPT [paper\|library]` | A-Mem, authors' retrieval and direct hits, with cost |
| `graphiti_gpu.sbatch` | `sbatch scripts/slurm/graphiti_gpu.sbatch DS SPLIT PROMPT` | Graphiti (graphiti-core 0.32.1, Relate) with cost; did not produce the reported row |
| `ingest_cost_gpu.sbatch` | `sbatch scripts/slurm/ingest_cost_gpu.sbatch DS` | maintenance cost per ingested turn for the simple plans |
| `stream_gpu.sbatch` | `sbatch scripts/slurm/stream_gpu.sbatch DS [PRESET...]` | update-stream experiments (refresh policies, HNSW health, scaling) |
| `latency_gpu.sbatch` | `sbatch scripts/slurm/latency_gpu.sbatch DS [N_QUESTIONS]` | cold/warm and concurrency latency |
| `llm_smoke_gpu.sbatch` | `sbatch scripts/slurm/llm_smoke_gpu.sbatch` | checks that the reader and judge servers start and answer |
| `build_gpu.sbatch`, `build.sbatch`, `run_plan.sbatch` | see headers | older single-step jobs |

`WRITER` is `reader` (Qwen3-8B), `judge` (gpt-oss-20b) or `writer32` (Qwen3-32B, served alone). Pass optional
settings through the environment, not through `--export=A,B=x,y` (sbatch splits `--export` at commas):
`RUN_TAG=... sbatch --export=ALL scripts/slurm/...`.
