#!/bin/bash
#SBATCH --job-name=mem27-ingest
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL
#SBATCH --time=00:45:00
# Maintenance cost per ingested turn for the simple plans: every history is fed from empty, one turn at a time,
# through the maintenance layer with the real embedder on the GPU. No LLM is involved.
# Usage (from the repo root): sbatch scripts/slurm/ingest_cost_gpu.sbatch DS [POLICIES...]
#   e.g. sbatch scripts/slurm/ingest_cost_gpu.sbatch locomo R0 R1 R2
# Pre-submission test (one history, CPU, real embedder): scripts/slurm/test_ingest_cpu.sh DS

set -euo pipefail
DS=${1:?dataset name under data/}
shift
POLICIES=("${@:-R0}")
[[ ${#POLICIES[@]} -gt 0 && -n "${POLICIES[0]}" ]] || POLICIES=(R0 R1 R2)

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} policies=${POLICIES[*]} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"%T start"
mkdir -p docs/final
uv run --no-sync python scripts/ingest_cost.py --dataset "data/${DS}" --encoder model \
  --policies "${POLICIES[@]}" --out "docs/final/ingest_cost_${DS}"
date +"%T done"
echo "ingest cost finished OK"
