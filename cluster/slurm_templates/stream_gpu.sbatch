#!/bin/bash
#SBATCH --job-name=mem27-stream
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
# Synthetic update stream (H4 refresh policies, H5 index health, scaling) for one dataset on one GPU, in ONE
# Python process (scripts/stream_matrix.py): the embedding model is loaded once, the first combination embeds
# every note live (one update note at a time, which measures the per-update embedding cost), every later
# combination reuses the embeddings from runs/stream-DS/embeddings.npz and charges that measured cost. Then the
# freshness scorer and the report generator run in the same process. No LLM is involved.
#
# Usage (from the repo root): sbatch [--time=HH:MM:SS] scripts/slurm/stream_gpu.sbatch DS [PRESET...]
#   presets: h4 h4_core version h5 scaling one_hop (default: h4 version h5); see `scripts/stream_matrix.py --help`
#   e.g. sbatch scripts/slurm/stream_gpu.sbatch synth_10k
#        sbatch --time=03:30:00 scripts/slurm/stream_gpu.sbatch synth_100k
#        sbatch --time=01:15:00 scripts/slurm/stream_gpu.sbatch synth_50k scaling
# Optional environment (sbatch --export=ALL,NAME=value ...):
#   STREAM_ARGS   extra arguments for stream_matrix.py, e.g. "--combo plan=bounded,ann=hnsw"
#   REPORT_OUT    report prefix (default runs/stream-DS/stream_report; e.g. docs/final/stream_DS)
# Outputs: runs/stream-DS/<plan>-<policy>-<ann>-<version>/ (bundles, traces, maintenance.json, freshness.json,
# index_health.jsonl for HNSW) and <REPORT_OUT>.md / .json.
# A job that hits its time limit can simply be resubmitted: finished combinations are skipped (--resume) and
# the embeddings are already cached. To redo a combination, delete its run directory first.
# Latencies and work timings from this job are GPU-node numbers (8 CPU threads for the index work).
# Pre-submission test (same driver, real embedder on CPU, short stream): scripts/slurm/test_stream_cpu.sh

set -euo pipefail
DS=${1:?dataset name under data/, e.g. synth_10k}
shift
PRESETS=("$@")
[[ ${#PRESETS[@]} -gt 0 ]] || PRESETS=(h4 version h5)

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1   # never re-sync the shared .venv from a job
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
# Timing hygiene: numpy's OpenBLAS pool, faiss and torch each keep their own thread pool. With all of them at 8
# threads on 8 cores, about one insert in five stalled for ~26 ms in the first CPU test (Nov 30), which swamped
# the sub-millisecond index work being measured. So numpy BLAS runs on one thread (index work per update is a
# single-core number) and idle OpenMP threads sleep instead of spinning. faiss and torch keep OMP_NUM_THREADS.
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUNS_DIR="runs/stream-${DS}"
REPORT_OUT=${REPORT_OUT:-${RUNS_DIR}/stream_report}
for f in notes.jsonl updates.jsonl questions_stream.jsonl; do
  [[ -s "data/${DS}/${f}" ]] || { echo "data/${DS}/${f} is missing; generate the dataset first (mem27.data.synth)" >&2; exit 2; }
done

echo "dataset=${DS} presets=${PRESETS[*]} extra=${STREAM_ARGS:-} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date +"%T start"
# shellcheck disable=SC2086  # STREAM_ARGS is a list of arguments on purpose
uv run --no-sync python scripts/stream_matrix.py --dataset "data/${DS}" --matrix "${PRESETS[@]}" \
  --encoder model --runs-dir "${RUNS_DIR}" --report-out "${REPORT_OUT}" --measure-rebuild --resume ${STREAM_ARGS:-}
date +"%T done"
echo "stream matrix finished OK"
