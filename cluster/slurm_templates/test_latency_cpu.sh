#!/bin/bash
# Pre-submission test for latency_gpu.sbatch on a standard node: the same driver (scripts/latency_run.py), one
# fresh process per (plan, repetition), with the REAL embedder and the REAL cross-encoder on CPU.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:30:00 bash scripts/slurm/test_latency_cpu.sh [DS [N_QUESTIONS [REPS]]]
# Default: locomo, 12 questions, 1 repetition, plans bm25 and hybrid (hybrid covers the embedder, BM25, the
# dense search and packing; every plan and control, and the statistics over repetitions, run in
# tests/test_latency.py with the stub encoder). Other plans: LAT_PLANS="hybrid_rerank" srun ...
# Each process with the embedder pays a torch import from scratch storage: 10.5 and 6.9 minutes on two standard
# nodes on Dec 1, and with bm25, hybrid and hybrid_rerank in one 30-minute test the second process did not
# finish. So: one embedder process per test run.
# Outputs go under $SCRATCH_ROOT/tmp/cpu_test/latency-<DS>, wiped first.
# The embedder runs on the CPU here, so torch gets all 8 threads and three client threads oversubscribe them:
# every number from this test is a CPU number on a handful of questions, a code-path check, not a result.
set -euo pipefail
source "$(pwd)/scripts/slurm/zaratan_env.sh"
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_NO_SYNC=1 TOKENIZERS_PARALLELISM=false
# MKL_NUM_THREADS must stay unset here: torch's CPU kernels use MKL, and MKL_NUM_THREADS=1 left torch with one
# thread (3.2 s per query embedding in the first run of this test, Dec 1).
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
DS=${1:-locomo}
N_QUESTIONS=${2:-12}
REPS=${3:-1}
read -r -a PLANS <<< "${LAT_PLANS:-bm25 hybrid}"
OUT="${SCRATCH_ROOT}/tmp/cpu_test/latency-${DS}"
rm -rf "${OUT}"
echo "host=$(hostname) cpus=${OMP_NUM_THREADS} account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
uptime
date +"%T start"
uv run --no-sync python scripts/latency_run.py --dataset "data/${DS}" --n-questions "${N_QUESTIONS}" \
  --repetitions "${REPS}" --plans "${PLANS[@]}" --encoder model --reranker model --out "${OUT}" \
  --exclusive-note "no; CPU pre-submission test on a shared standard node"
date +"%T measurements done"

uv run --no-sync python - "${OUT}" "${N_QUESTIONS}" "${REPS}" "${PLANS[@]}" <<'PY'
import json
import sys
from pathlib import Path

out, n, reps, plans = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
report = json.loads((out / "latency.json").read_text())
assert report["meta"]["failures"] == [], report["meta"]["failures"]
assert report["meta"]["isolation"].startswith("one fresh process"), report["meta"]["isolation"]
assert list(report["summary"]) == plans, list(report["summary"])
assert (out / "latency.md").exists() and (out / "env.json").exists()
assert len(list((out / "raw").glob("*.json"))) == len(plans) * reps
for plan in plans:
    runs = report["repetitions"][plan]
    assert len(runs) == reps, plan
    for run in runs:
        for part in (run["cold"], run["warm"], run["concurrency"]["1"], run["concurrency"]["3"]):
            assert part["latency_ms"]["n"] == n == len(part["raw_ms"]), (plan, part["latency_ms"])
            assert 0 < part["latency_ms"]["p50"] <= part["latency_ms"]["p95"], plan
        assert run["cold"]["first_query_ms"] >= run["warm"]["latency_ms"]["min"], plan
        if plan != "bm25":
            assert run["runtime"]["encoder"] == "Qwen/Qwen3-Embedding-0.6B", run["runtime"]
            assert run["process"]["encoder_load_ms"] > 100 and run["warm"]["stage_group_p50_ms"]["embed_query"] > 0
        if plan == "hybrid_rerank":
            assert run["reranker"].startswith("cross-encoder/") and run["warm"]["stage_group_p50_ms"]["rerank"] > 0
    stats = report["summary"][plan]
    print(
        f"{plan}: cold first {stats['cold_first_ms']['median']:.0f} ms, warm p50 {stats['warm_p50_ms']['median']:.1f} ms, "
        f"q/s ratio c3/c1 {stats['throughput_ratio']['median']:.2f}, tokenizer retries {stats['tokenizer_retries']}"
    )
print("output checks passed")
PY
cat "${OUT}/latency.md"
date +"%T done"
echo "latency CPU test finished OK"
