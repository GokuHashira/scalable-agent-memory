#!/bin/bash
#SBATCH --job-name=mem27-build
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=gpu
#SBATCH --gpus=a100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL
#SBATCH --time=00:30:00
# Build per-history indexes on one GPU (embeddings, BM25, summaries, links).
# Usage (from the repo root): sbatch scripts/slurm/build_gpu.sbatch DS [COMPONENTS]
#   e.g. sbatch scripts/slurm/build_gpu.sbatch locomo bm25,dense,summary_first,links
# For an H100 instead: sbatch --gpus=h100:1 scripts/slurm/build_gpu.sbatch ...
# Test first on a standard node: scripts/slurm/test_build_cpu.sh (see its header).

set -euo pipefail
DS=${1:?dataset name under data/, e.g. locomo}
COMPONENTS=${2:-bm25,dense,summary_first,links}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1   # never re-sync the shared .venv from a job
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} components=${COMPONENTS}"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

uv run --no-sync python scripts/build_indexes.py --dataset "data/${DS}" --plans "${COMPONENTS}" --encoder model
