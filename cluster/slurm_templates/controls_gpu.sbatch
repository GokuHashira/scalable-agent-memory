#!/bin/bash
#SBATCH --job-name=mem27-controls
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
#SBATCH --time=01:00:00
# Hybrid + cross-encoder rerank and hybrid + MMR controls for one dataset, from the persisted hybrid indexes
# (run scripts/slurm/dataset_gpu.sbatch for the dataset first). Writes runs/hybrid_rerank-DS-seed0-warm and
# runs/hybrid_mmr-DS-seed0-warm, then the recall table for the controls next to the six plans.
# Usage (from the repo root): sbatch scripts/slurm/controls_gpu.sbatch DS
# Reader and judge: chain scripts/slurm/eval_gpu.sbatch on the two run directories.
# Pre-submission test: tests/test_controls.py, and scripts/run_controls.py --limit on a slice with the real models.

set -euo pipefail
DS=${1:?dataset name under data/}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"%T controls start"
uv run --no-sync python scripts/run_controls.py --dataset "data/${DS}" --encoder model --reranker model
# No recall table here: scripts/evaluate.py writes a retrieval-only metrics.json into every run directory it
# is given, which overwrites the accuracy metrics.json of runs the reader and judge have already scored (this
# happened on Nov 30 and had to be regenerated). The chained eval_gpu.sbatch reports recall for the controls.
date +"%T done"
echo "controls finished OK"
