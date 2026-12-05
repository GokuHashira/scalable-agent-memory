#!/bin/bash
#SBATCH --job-name=mem27-graphiti
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL
#SBATCH --time=08:00:00
# Graphiti (Zep's temporal knowledge graph) on the frozen setup, end to end in one job on one H100:
#   1. start the writer (the reader model, Qwen3-8B); 20-turn preflight; ingest every history turn by turn through
#      Graphiti (embedded Relate graph per history) with full cost accounting; write evidence bundles to
#      runs/graphiti-DS (cost in maintenance.json);
#   2. answer the SPLIT questions with the reader (Qwen3-8B, the same server);
#   3. judge them with gpt-oss-20b.
# Usage (from the repo root): sbatch scripts/slurm/graphiti_gpu.sbatch DS SPLIT PROMPT [LIMIT_HISTORIES]
#   e.g. sbatch scripts/slurm/graphiti_gpu.sbatch locomo test configs/prompts/reader_locomo.txt
# Pre-submission test: scripts/slurm/test_graphiti_cpu.sh (node-local environment, real embedder, real graph
# database, fake writer; also tests the preflight).

set -euo pipefail
DS=${1:?dataset name under data/}
SPLIT=${2:?dev | test | all}
PROMPT=${3:?reader prompt file}
LIMIT=${4:-}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=4            # several histories are ingested in parallel threads
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} writer=reader split=${SPLIT} limit='${LIMIT}'"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
source scripts/slurm/graphiti_env.sh
READER_GPU_FRACTION=0.44            # leave room for the embedder next to the two language models
JUDGE_GPU_FRACTION=0.44
finish() { stop_llms; remove_local_graphiti; }

date +"%T starting writer (reader model)"
start_llms reader
trap finish EXIT
use_local_graphiti
WRITER_URL=${READER_URL}
uv run --no-sync python scripts/llm_smoke.py --endpoint "writer=${WRITER_URL}" \
  --out "logs/llm_smoke_writer_${SLURM_JOB_ID}.json"

# RUN_TAG (optional, via sbatch --export=ALL,RUN_TAG=...) keeps runs apart.
RUN="runs/graphiti${RUN_TAG:+-${RUN_TAG}}-${DS}"
if [[ -e "${RUN}/bundles.jsonl" ]]; then
  echo "REFUSING TO OVERWRITE ${RUN}: it already holds bundles; pass a different RUN_TAG" >&2
  exit 4
fi

source scripts/slurm/graphiti_preflight.sh   # stops the job here if Graphiti cannot build a graph with this writer

date +"%T ingesting with Graphiti"
"${GRAPHITI_PY}" scripts/run_graphiti_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" \
  --encoder model --concurrency "${GRAPHITI_CONCURRENCY:-10}" --out "${RUN}" ${LIMIT:+--limit-histories "${LIMIT}"}
date +"%T Graphiti finished; cost is in ${RUN}/maintenance.json"

date +"%T reader stage"
uv run --no-sync python - "data/${DS}" "${PROMPT}" "${SPLIT}" "${RUN}" <<'PY'
import os
import sys
import time
from pathlib import Path

from mem27.eval.reader import run_reader

data, prompt, split, *runs = sys.argv[1:]
for run in runs:
    began = time.time()
    run_reader(run, data, os.environ["READER_URL"], prompt, split=split, out_name="answers.jsonl",
               cache=f"runs/_cache/reader.{Path(run).name}.sqlite", reuse=True)
    print(f"{time.strftime('%H:%M:%S')} reader done: {run} ({time.time() - began:.0f}s)", flush=True)
PY
date +"%T starting judge"
if ! start_llms judge; then
  echo "JUDGE DID NOT START: bundles, cost and reader answers are saved; judging still to do" >&2
  exit 3
fi
trap finish EXIT
date +"%T judge stage"
uv run --no-sync python scripts/eval_runs.py --runs "${RUN}" --data "data/${DS}" \
  --prompt "${PROMPT}" --split "${SPLIT}" --tag '' --skip-reader --reader-endpoint "${READER_URL}" \
  --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' --cache-tag "graphiti${RUN_TAG:+-${RUN_TAG}}"
date +"%T done"
echo "graphiti finished OK"
