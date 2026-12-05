#!/bin/bash
#SBATCH --job-name=mem27-llm-smoke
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
#SBATCH --time=01:00:00
# Model test for the serving stack: bring up Qwen3-8B (reader) and gpt-oss-20b (judge / memory writer) under
# vLLM on one H100, check both answer correctly through the project's client, and measure throughput at
# reader-sized prompts. Writes logs/llm_smoke_<jobid>.json. The servers stop when the job ends.
# Usage (from the repo root): sbatch scripts/slurm/llm_smoke_gpu.sbatch
# This is itself the pre-submission test for every later LLM job (model tests may use a GPU).
# Before submitting it: bash -n on this file and serve_llms.sh, and scripts/slurm/test_llm_cpu.sh on a
# standard node (imports vLLM and the client, checks the model snapshots resolve).

set -euo pipefail

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
date +"%T starting servers"
start_llms reader judge
date +"%T servers ready"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader

uv run --no-sync python scripts/llm_smoke.py \
  --endpoint "reader=${READER_URL}" --endpoint "judge=${JUDGE_URL}" \
  --notes data/locomo/notes.jsonl --out "logs/llm_smoke_${SLURM_JOB_ID}.json"

# End-to-end check of the reader -> judge -> metrics path on the 10-question slice left by
# scripts/slurm/test_build_cpu.sh, so the full evaluation job is exercised before it is submitted.
SLICE="${SCRATCH_ROOT}/tmp/cpu_test/locomo"
if [[ -f "${SLICE}/runs/hybrid-locomo-seed0-warm/bundles.jsonl" ]]; then
  date +"%T reader and judge on the test slice"
  uv run --no-sync python scripts/eval_runs.py \
    --runs "${SLICE}/runs/hybrid-locomo-seed0-warm" "${SLICE}/runs/bm25-locomo-seed0-warm" \
    --data "${SLICE}" --prompt configs/prompts/reader_locomo.txt --split all --tag smoke \
    --reader-endpoint "${READER_URL}" --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' \
    --cache-tag "smoke${SLURM_JOB_ID}"
  head -c 1200 "${SLICE}/runs/hybrid-locomo-seed0-warm/answers.smoke.jsonl"
  echo
else
  echo "no test slice at ${SLICE}; run scripts/slurm/test_build_cpu.sh locomo first" >&2
  exit 1
fi
date +"%T done"
stop_llms
echo "llm smoke finished OK"
