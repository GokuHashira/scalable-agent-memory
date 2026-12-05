#!/bin/bash
#SBATCH --job-name=mem27-amem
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
# A-Mem on the frozen setup, end to end in one job on one H100:
#   1. start the writer model; ingest every history turn by turn through A-Mem with full cost accounting;
#      write evidence bundles to the run directory (cost in maintenance.json);
#   2. answer the SPLIT questions with the reader (Qwen3-8B);
#   3. judge them with gpt-oss-20b.
# Usage (from the repo root): sbatch scripts/slurm/amem_gpu.sbatch DS WRITER SPLIT PROMPT [IMPL] [LIMIT_HISTORIES]
#   WRITER is `reader` (Qwen3-8B writes memory) or `judge` (gpt-oss-20b writes memory)
#   IMPL is `paper` (default; the code behind the paper's results, run directory runs/amem-DS) or `library`
#     (the agiresearch/A-mem package as shipped, run directory runs/amem_library-DS); see amem_frozen.py
#   RUN_TAG (optional, via --export) is added to the run directory name: runs/amem-TAG-DS
#   e.g. sbatch scripts/slurm/amem_gpu.sbatch locomo reader test configs/prompts/reader_locomo.txt paper
# Extra adapter options go in AMEM_ARGS, e.g. sbatch --export=ALL,AMEM_ARGS="--temperature 0" ...
# Pre-submission test: scripts/slurm/test_amem_cpu.sh (node-local environment, real embedder, fake endpoint).

set -euo pipefail
DS=${1:?dataset name under data/}
WRITER=${2:?reader | judge}
SPLIT=${3:?dev | test | all}
PROMPT=${4:?reader prompt file}
IMPL=${5:-paper}
LIMIT=${6:-}
# RUN_TAG (optional, via sbatch --export=ALL,RUN_TAG=...) keeps runs with different writers apart.
case "${IMPL}" in
  paper) RUN="runs/amem${RUN_TAG:+-${RUN_TAG}}-${DS}" ;;
  library) RUN="runs/amem_library${RUN_TAG:+-${RUN_TAG}}-${DS}" ;;
  *) echo "IMPL must be paper or library, not '${IMPL}'" >&2; exit 2 ;;
esac

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=4            # several histories are ingested in parallel threads
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} writer=${WRITER} split=${SPLIT} impl=${IMPL} limit='${LIMIT}' extra='${AMEM_ARGS:-}'"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
source scripts/slurm/amem_env.sh
READER_GPU_FRACTION=0.44            # leave room for the embedder next to the two language models
JUDGE_GPU_FRACTION=0.44
finish() { stop_llms; remove_local_amem; }

date +"%T starting writer (${WRITER})"
start_llms "${WRITER}"
trap finish EXIT
use_local_amem
case "${WRITER}" in
  judge) WRITER_URL=${JUDGE_URL} ;;
  reader) WRITER_URL=${READER_URL} ;;
  writer32) WRITER_URL=${WRITER32_URL} ;;
  *) echo "WRITER must be reader, judge or writer32" >&2; exit 2 ;;
esac
uv run --no-sync python scripts/llm_smoke.py --endpoint "writer=${WRITER_URL}" \
  --out "logs/llm_smoke_writer_${SLURM_JOB_ID}.json"

if [[ -e "${RUN}/bundles.jsonl" ]]; then
  echo "REFUSING TO OVERWRITE ${RUN}: it already holds bundles; pass a different RUN_TAG" >&2
  exit 4
fi

amem_preflight   # stops the job here if this writer cannot answer A-Mem's prompts in the form A-Mem parses

date +"%T ingesting with A-Mem (${IMPL})"
# shellcheck disable=SC2086  # AMEM_ARGS is a list of options
"${AMEM_PY}" scripts/run_amem_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" --impl "${IMPL}" \
  --encoder model --concurrency 10 --out "${RUN}" ${LIMIT:+--limit-histories "${LIMIT}"} ${AMEM_ARGS:-}
date +"%T A-Mem finished; cost is in ${RUN}/maintenance.json"

if [[ "${WRITER}" == writer32 ]]; then
  date +"%T stopping the 32B writer; the reader and judge need the GPU"
  KEEP_LOCAL_ENV=1 stop_llms
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
fi
if [[ "${WRITER}" != reader ]]; then
  date +"%T starting reader"
  if ! start_llms reader; then
    echo "READER DID NOT START: bundles and cost are saved; reading and judging still to do" >&2
    exit 3
  fi
  trap finish EXIT
fi
date +"%T reader stage"
RUN_DIRECT="$(dirname "${RUN}")/$(basename "${RUN}" | sed "s/amem/amem_direct/")"   # direct hits only, same memory
uv run --no-sync python - "data/${DS}" "${PROMPT}" "${SPLIT}" "${RUN}" "${RUN_DIRECT}" <<'PY'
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
if [[ "${WRITER}" != judge ]]; then
  date +"%T starting judge"
  if ! start_llms judge; then
    echo "JUDGE DID NOT START: bundles, cost and reader answers are saved; judging still to do" >&2
    exit 3
  fi
  trap finish EXIT
fi
date +"%T judge stage"
uv run --no-sync python scripts/eval_runs.py --runs "${RUN}" "${RUN_DIRECT}" --data "data/${DS}" \
  --prompt "${PROMPT}" --split "${SPLIT}" --tag '' --skip-reader --reader-endpoint "${READER_URL}" \
  --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' --cache-tag "amem-${IMPL}${RUN_TAG:+-${RUN_TAG}}"
date +"%T done"
echo "amem finished OK"
