#!/bin/bash
# Pre-submission test for ingest_cost_gpu.sbatch on a standard node: one history, eager policy, real embedder.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:30:00 bash scripts/slurm/test_ingest_cpu.sh DS
set -euo pipefail
DS=${1:?dataset name under data/}
source "$(pwd)/scripts/slurm/zaratan_env.sh"
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
date +"%T start"
uv run --no-sync python scripts/ingest_cost.py --dataset "data/${DS}" --encoder model --policies R0 R2 \
  --limit-histories 1 --out "${SCRATCH_ROOT}/tmp/cpu_test/ingest_cost_${DS}"
date +"%T done"
echo "ingest CPU test finished OK"
