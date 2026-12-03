#!/bin/bash
#SBATCH --job-name=mem27-allmem
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL
#SBATCH --time=04:00:00
# All-Mem on the frozen setup, end to end in one job on one H100:
#   1. start the writer model; build every history's memory bank with full cost accounting; write evidence
#      bundles for the paper setting (runs/allmem-DS) and the budget-matched one (runs/allmem_k20-DS);
#   2. start the reader (Qwen3-8B) and answer the SPLIT questions for both;
#   3. judge them with the judge model (gpt-oss-20b), started here if it is not already the writer.
# Usage (from the repo root): sbatch scripts/slurm/allmem_gpu.sbatch DS WRITER SPLIT PROMPT [LIMIT_HISTORIES]
#   WRITER is `judge` (gpt-oss-20b writes memory), `reader` (Qwen3-8B) or `writer32` (Qwen3-32B, served alone)
#   e.g. sbatch scripts/slurm/allmem_gpu.sbatch locomo judge test configs/prompts/reader_locomo.txt
# LLM replies are cached in runs/allmem-DS/llm_cache.sqlite, so a rerun after a timeout resumes for free.
# Pre-submission test: scripts/run_allmem_frozen.py --fake-llm --encoder stub (login node), plus the model
# checks in scripts/slurm/test_llm_cpu.sh.

set -euo pipefail
DS=${1:?dataset name under data/}
WRITER=${2:?judge | reader}
SPLIT=${3:?dev | test | all}
PROMPT=${4:?reader prompt file}
LIMIT=${5:-}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} writer=${WRITER} split=${SPLIT} limit='${LIMIT}'"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
# Leave room on the GPU for the embedder (about 2 GB) next to the two language models.
READER_GPU_FRACTION=0.44
JUDGE_GPU_FRACTION=0.44

date +"%T starting writer (${WRITER})"
start_llms "${WRITER}"
case "${WRITER}" in
  judge) WRITER_URL=${JUDGE_URL} ;;
  reader) WRITER_URL=${READER_URL} ;;
  writer32) WRITER_URL=${WRITER32_URL} ;;
  *) echo "WRITER must be reader, judge or writer32" >&2; exit 2 ;;
esac
uv run --no-sync python scripts/llm_smoke.py --endpoint "writer=${WRITER_URL}" \
  --out "logs/llm_smoke_writer_${SLURM_JOB_ID}.json"

date +"%T building memory banks"
# RUN_TAG (optional, via sbatch --export=ALL,RUN_TAG=...) keeps runs with different writers apart:
# runs/allmem-<tag>-DS and runs/allmem_k20-<tag>-DS. Without it the directories are runs/allmem-DS etc.
RUN="runs/allmem${RUN_TAG:+-${RUN_TAG}}-${DS}"
uv run --no-sync python scripts/run_allmem_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" \
  --encoder model --out "${RUN}" ${LIMIT:+--limit-histories "${LIMIT}"}
date +"%T memory banks built; cost is in ${RUN}/maintenance.json"

# Reader, then judge, over both retrieval settings. The reader stage always runs before the judge is started,
# so a judge start-up failure costs no reader work. With a limited number of histories the bundles cover only
# those histories' questions, which is all the reader is asked to answer.
RUNS=("${RUN}" "runs/allmem_k20${RUN_TAG:+-${RUN_TAG}}-${DS}")
if [[ "${WRITER}" == writer32 ]]; then
  date +"%T stopping the 32B writer; the reader and judge need the GPU"
  KEEP_LOCAL_ENV=1 stop_llms
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
fi
if [[ "${WRITER}" != reader ]]; then
  date +"%T starting reader"
  if ! start_llms reader; then
    echo "READER DID NOT START: bundles and cost are saved; reading and judging still to do" >&2
    stop_llms
    exit 3
  fi
fi
date +"%T reader stage"
uv run --no-sync python - "data/${DS}" "${PROMPT}" "${SPLIT}" "${RUNS[@]}" <<'PY'
import os
import sys
import time
from pathlib import Path

from mem27.eval.reader import run_reader

data, prompt, split, *runs = sys.argv[1:]
for run in runs:
    began = time.time()
    run_reader(run, data, os.environ["READER_URL"], prompt, split=split, out_name="answers.jsonl",
               cache=f"runs/_cache/reader.allmem.{Path(run).name}.sqlite", reuse=True)
    print(f"{time.strftime('%H:%M:%S')} reader done: {run} ({time.time() - began:.0f}s)", flush=True)
PY
if [[ "${WRITER}" != judge ]]; then
  date +"%T starting judge"
  if ! start_llms judge; then
    echo "JUDGE DID NOT START: bundles, cost and reader answers are saved; judging still to do" >&2
    stop_llms
    exit 3
  fi
fi
date +"%T judge stage"
uv run --no-sync python scripts/eval_runs.py --runs "${RUNS[@]}" --data "data/${DS}" \
  --prompt "${PROMPT}" --split "${SPLIT}" --tag '' --skip-reader --reader-endpoint "${READER_URL}" \
  --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' --cache-tag "allmem${RUN_TAG:+-${RUN_TAG}}"
date +"%T done"
stop_llms
echo "allmem finished OK"
