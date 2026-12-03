#!/bin/bash
#SBATCH --job-name=mem27-latency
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
#SBATCH --time=04:00:00
# Cold vs warm and concurrency 1 vs 3 retrieval latency for one dataset: the six plans and the two controls
# (hybrid_rerank, hybrid_mmr), from the persisted indexes in data/DS/index. No LLM, no index build.
# One fresh Python process per (plan, repetition), so every cold pass really is the first use of the model in
# its process; this costs one torch import and model load per process (the price of an honest cold number).
# Protocol and definitions: src/mem27/retrieval/latency.py (module docstring) and the "What these numbers mean"
# section of the report it writes.
#
# Usage (from the repo root): sbatch [--time=HH:MM:SS] scripts/slurm/latency_gpu.sbatch DS [N_QUESTIONS]
#   N_QUESTIONS  questions per pass, evenly spaced over data/DS/questions.jsonl (default 200)
#   e.g. sbatch scripts/slurm/latency_gpu.sbatch locomo
#        sbatch --time=06:00:00 scripts/slurm/latency_gpu.sbatch lme_s 100
# Wall time is dominated by 21 torch imports from scratch storage (about 3 minutes each on an H100 node in the
# Nov 29-30 jobs, 7-10 minutes on standard nodes on Dec 1), not by the queries. A job that runs out of time
# leaves raw/<plan>-rep<k>.json for the finished processes but no report; resubmit with more time.
# Optional environment (sbatch --export=ALL,NAME=value ...):
#   LAT_REPS      repetitions per plan (default 3)
#   LAT_THREADS   OMP threads per query thread (default 1, see below)
#   LAT_ARGS      extra arguments for scripts/latency_run.py, e.g. "--plans bm25 dense hybrid"
#   LAT_OUT       output directory (default runs/latency-DS)
# Outputs: <LAT_OUT>/latency.md (tables), latency.json (every raw latency, per-stage times, environment),
# env.json, raw/<plan>-rep<k>.json (one file per process).
#
# Threads: the embedder runs on the GPU, so the CPU side of a query is single-threaded work (BM25 in Python,
# an exact FAISS search over a few hundred vectors, packing). OMP and BLAS pools are therefore pinned to one
# thread per query thread: concurrency 3 then uses at most 3 of the job's 8 cores and never oversubscribes them.
# Node sharing: by default this job does not request --exclusive. Slurm confines it to its own 8 cores and one
# GPU; other users' jobs may run on the other 88 cores and 3 GPUs of the node. Load averages and every GPU's
# utilisation are recorded at the start and the end, and at the start of every process, so a disturbed run can
# be recognised. The plan's protocol asks for an exclusive node; that is possible:
#   sbatch --exclusive --export=ALL,LAT_EXCLUSIVE=1 scripts/slurm/latency_gpu.sbatch DS
# `sbatch --test-only --exclusive` (Dec 1) allocates all 96 processors of a 4x H100 node with the one requested
# GPU: nobody else can run there, the other three GPUs sit idle for the duration, and with the partition's
# billing weights (CPU 1.0, Mem 0.25/G, H100 144) that is about 96 + 8 + 144 = 248 SU/h instead of 160 SU/h.
# It also has to wait for a completely idle H100 node.
# Pre-submission test (same driver, real embedder on CPU, 12 questions): scripts/slurm/test_latency_cpu.sh

set -euo pipefail
DS=${1:?dataset name under data/, e.g. locomo}
N_QUESTIONS=${2:-200}

source "${SLURM_SUBMIT_DIR}/scripts/slurm/zaratan_env.sh"   # caches under scratch; refuses to run outside it
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export UV_NO_SYNC=1   # never re-sync the shared .venv from a job
export OMP_NUM_THREADS=${LAT_THREADS:-1} OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=${LAT_OUT:-runs/latency-${DS}}
if [[ -n "${LAT_EXCLUSIVE:-}" ]]; then
  NOTE="yes (--exclusive requested; job ${SLURM_JOB_ID:-?} holds all of $(hostname -s))"
else
  NOTE="no; shared GPU node, job confined to ${SLURM_CPUS_PER_TASK:-?} cores and 1 GPU, node load recorded below"
fi
echo "dataset=${DS} n_questions=${N_QUESTIONS} reps=${LAT_REPS:-3} host=$(hostname) gpu=${CUDA_VISIBLE_DEVICES:-unset} account=${SLURM_JOB_ACCOUNT:-unset} omp=${OMP_NUM_THREADS}"
echo "cpus allowed: $(nproc) of $(nproc --all); exclusive: ${NOTE}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "--- node load at start"; uptime
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader || true
date +"%T latency start"
# shellcheck disable=SC2086  # LAT_ARGS is a list of words on purpose
uv run --no-sync python scripts/latency_run.py --dataset "data/${DS}" --n-questions "${N_QUESTIONS}" \
  --repetitions "${LAT_REPS:-3}" --encoder model --reranker model --out "${OUT}" --exclusive-note "${NOTE}" \
  ${LAT_ARGS:-}
date +"%T latency done"
echo "--- node load at end"; uptime
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader || true
cat "${OUT}/latency.md"
echo "latency finished OK"
