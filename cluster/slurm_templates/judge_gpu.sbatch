#!/bin/bash
#SBATCH --job-name=mem27-judge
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
#SBATCH --time=02:00:00
# Judge-only pass: gpt-oss-20b alone on the GPU scores answers that a reader job has already written, then the
# metrics are computed. No reader is started.
# Usage (from the repo root): sbatch scripts/slurm/judge_gpu.sbatch DS PROMPT SPLIT TAG RUN_DIR [RUN_DIR ...]
#   (same arguments as eval_gpu.sbatch; PROMPT is only recorded, the reader is skipped)
# To reuse verdicts cached by another job, pass its cache tag: sbatch --export=ALL,CACHE_TAG=allmem ...

set -euo pipefail
DS=${1:?dataset name under data/}
PROMPT=${2:?reader prompt file the answers were produced with}
SPLIT=${3:?dev | test | all}
TAG=${4-}
shift 4
RUNS=("$@")
[[ ${#RUNS[@]} -gt 0 ]] || { echo "no run directories given" >&2; exit 1; }

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "dataset=${DS} split=${SPLIT} tag='${TAG}' runs=${#RUNS[@]}"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
JUDGE_GPU_FRACTION=0.85   # the judge has the GPU to itself
date +"%T starting judge"
start_llms judge
date +"%T judge ready"
uv run --no-sync python scripts/llm_smoke.py --endpoint "judge=${JUDGE_URL}" \
  --out "logs/llm_smoke_judge_${SLURM_JOB_ID}.json"
uv run --no-sync python scripts/eval_runs.py --runs "${RUNS[@]}" --data "data/${DS}" --prompt "${PROMPT}" \
  --split "${SPLIT}" --tag "${TAG}" --skip-reader --reader-endpoint "${JUDGE_URL}" \
  --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' --cache-tag "${CACHE_TAG:-${TAG:-pinned}}"
date +"%T done"
stop_llms
echo "judge finished OK"
