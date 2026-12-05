#!/bin/bash
#SBATCH --job-name=mem27-dataset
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
# Whole reader-free pipeline for one dataset on one GPU, in one Python process (scripts/run_dataset.py): build
# every index component, run the six plans, write the recall table, and score the encoder-skipping cascades
# (AgentIR margin rule).
# Usage (from the repo root): sbatch scripts/slurm/dataset_gpu.sbatch DS
#   e.g. sbatch scripts/slurm/dataset_gpu.sbatch locomo
# GPU type: h100 by default because the a100 queue was a week deep on Nov 28; for an A100 pass --gpus=a100:1.
# Account: set YOUR_SLURM_ACCOUNT in the header above (or pass --account=... to sbatch).
# Latencies from this job are GPU-node latencies and are not the exclusive-CPU-node numbers of the midterm table.
# Pre-submission test (same commands on a small slice, standard node): scripts/slurm/test_build_cpu.sh

set -euo pipefail
DS=${1:?dataset name under data/, e.g. locomo}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1   # never re-sync the shared .venv from a job
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "dataset=${DS} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

date +"%T pipeline start"
mkdir -p docs/final
uv run --no-sync python scripts/run_dataset.py --dataset "data/${DS}" --encoder model \
  --runs-dir runs --out-prefix docs/final --split-from "data/${DS}/questions.jsonl"
date +"%T done"
echo "dataset pipeline finished OK"
