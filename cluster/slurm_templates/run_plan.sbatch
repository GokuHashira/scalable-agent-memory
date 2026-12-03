#!/bin/bash
#SBATCH --job-name=mem27-run
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --partition=standard
#SBATCH --exclusive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL
#SBATCH --time=2:00:00
#SBATCH --array=0-2
# Run plans as a job array, one task per plan; timings are only valid from compute nodes.
# Usage: sbatch scripts/slurm/run_plan.sbatch PLANS DS CACHE [extra run_plan.py args]
#   e.g. bm25,dense,hybrid lme_s warm
#   e.g. --array=0-0 ... hybrid lme_s warm --limit 50 --out runs/_det_check   (extra args apply to every task)
# The array size must match the number of plans (default 0-2 = three plans); override with --array=0-N.

set -euo pipefail
IFS=',' read -r -a PLANS <<< "${1:?comma-separated plan names, e.g. bm25,dense,hybrid}"
DS=${2:?dataset name, e.g. lme_s}
RUN_CACHE=${3:-warm}   # not "CACHE": keep job variables distinct from anything the env script sets
shift 3
EXTRA_ARGS=("$@")
PLAN=${PLANS[$SLURM_ARRAY_TASK_ID]:?no plan for array task ${SLURM_ARRAY_TASK_ID}}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1   # never re-sync the shared .venv from a job (concurrent array tasks raced on it); sync once on the login node
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=1
# all 16 cores of the exclusive node: one thread made Qwen query encoding ~3.4 s/query (2026-10-15 runs)

echo "task=${SLURM_ARRAY_TASK_ID} plan=${PLAN} dataset=${DS} cache=${RUN_CACHE}"
echo "host=$(hostname)"

EXTRA=()
if [[ "${RUN_CACHE}" == "cold" ]]; then EXTRA+=(--no-warmup); fi
uv run --no-sync python scripts/run_plan.py --plan "${PLAN}" --dataset "data/${DS}" --encoder model \
  --seed 0 --cache "${RUN_CACHE}" ${EXTRA[@]+"${EXTRA[@]}"} ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}  # safe when empty

