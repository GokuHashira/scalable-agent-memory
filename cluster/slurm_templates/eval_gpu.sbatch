#!/bin/bash
#SBATCH --job-name=mem27-eval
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
# Reader (Qwen3-8B) and judge (gpt-oss-20b) over finished run directories, on one H100.
# The servers start inside the job and stop when it ends; every response is cached under runs/_cache, so a
# rerun after a timeout only pays for what is missing (pass the same TAG).
# Usage (from the repo root):
#   sbatch scripts/slurm/eval_gpu.sbatch DS PROMPT SPLIT TAG RUN_DIR [RUN_DIR ...]
#   e.g. sbatch scripts/slurm/eval_gpu.sbatch locomo configs/prompts/reader_locomo.txt test '' \
#          runs/hybrid-locomo-seed0-warm runs/gold_locomo
# TAG '' writes answers.jsonl / metrics.json; any other tag writes answers.<TAG>.jsonl / metrics.<TAG>.json.
# Two stages in one job: the reader (Qwen3-8B) answers every run first; the judge (gpt-oss-20b) is started
# only afterwards, so a judge start-up failure never costs the reader work (exit code 3 in that case).

set -euo pipefail
DS=${1:?dataset name under data/}
PROMPT=${2:?reader prompt file}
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

echo "dataset=${DS} prompt=${PROMPT} split=${SPLIT} tag='${TAG}' runs=${#RUNS[@]}"
echo "host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

source scripts/slurm/serve_llms.sh
CACHE_TAG=${TAG:-pinned}
SFX=${TAG:+.${TAG}}

# Stage 1: reader only. Qwen3-8B starts alone, answers a short preflight, then reads every run directory.
# Answers are written per run directory and cached, so nothing here is lost if the judge stage fails.
date +"%T starting reader"
start_llms reader
date +"%T reader ready"
uv run --no-sync python scripts/llm_smoke.py --endpoint "reader=${READER_URL}" \
  --notes "data/${DS}/notes.jsonl" --out "logs/llm_smoke_reader_${SLURM_JOB_ID}.json"
# One Python process for all runs: a fresh process can take minutes to start from scratch storage.
uv run --no-sync python - "data/${DS}" "${PROMPT}" "${SPLIT}" "answers${SFX}.jsonl" "${CACHE_TAG}" "${RUNS[@]}" <<'PY'
import os
import sys
import time
from pathlib import Path

from mem27.eval.reader import run_reader

data, prompt, split, out_name, cache_tag, *runs = sys.argv[1:]
for run in runs:
    began = time.time()
    run_reader(run, data, os.environ["READER_URL"], prompt, split=split, out_name=out_name,
               cache=f"runs/_cache/reader.{cache_tag}.{Path(run).name}.sqlite", reuse=True)
    print(f"{time.strftime('%H:%M:%S')} reader done: {run} ({time.time() - began:.0f}s)", flush=True)
PY
date +"%T reader stage finished for ${#RUNS[@]} runs"

# Stage 2: judge. gpt-oss-20b is added next to the reader. If it cannot start, the job ends here with the
# reader answers kept; rerun the judge later with:  scripts/eval_runs.py --skip-reader ...
date +"%T starting judge"
if ! start_llms judge; then
  echo "JUDGE DID NOT START: reader answers are saved; judging still to do" >&2
  stop_llms
  exit 3
fi
date +"%T judge ready"
uv run --no-sync python scripts/llm_smoke.py --endpoint "judge=${JUDGE_URL}" \
  --out "logs/llm_smoke_judge_${SLURM_JOB_ID}.json"
uv run --no-sync python scripts/eval_runs.py --runs "${RUNS[@]}" --data "data/${DS}" --prompt "${PROMPT}" \
  --split "${SPLIT}" --tag "${TAG}" --skip-reader --reader-endpoint "${READER_URL}" \
  --judge-endpoint "${JUDGE_URL}" --j2-endpoint '' --cache-tag "${CACHE_TAG}"
date +"%T done"
stop_llms
echo "eval finished OK"
