#!/bin/bash
# Pre-submission test for stream_gpu.sbatch on a standard node: the same single-process driver
# (scripts/stream_matrix.py) with the REAL embedder on CPU. It runs the `test` preset (hybrid R0; summary_first
# R0 and R1; bounded R0, R1 and R2; dense on HNSW with rebuilds; hybrid with version policy hide), then the
# freshness scorer and the report, and checks the outputs.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:40:00 bash scripts/slurm/test_stream_cpu.sh [N_NOTES | DS LIMIT]
# Default: a generated world of N_NOTES=600 notes (about 320 base notes, 280 updates, 60 stream questions),
# written to $SCRATCH_ROOT/tmp/cpu_test/data/synth_cpu and run over its whole stream. The CPU embeds only a few
# notes per second (the 5,468 base notes of synth_10k did not finish in 15 minutes on 8 cores, Nov 30), which is
# why the default is not a slice of synth_10k. `DS LIMIT` instead feeds the first LIMIT updates of data/DS
# (questions dated after the cut are not asked); its base corpus is still embedded whole.
# Outputs go under $SCRATCH_ROOT/tmp/cpu_test/stream-<name>, wiped first so the embeddings are computed live.
# Loading the model alone took 9 minutes on a cold node. Numbers from this test are CPU numbers on a toy
# stream: a code-path check, not results.
set -euo pipefail
source "$(pwd)/scripts/slurm/zaratan_env.sh"
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_NO_SYNC=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
# Timing hygiene: numpy's OpenBLAS pool, faiss and torch each keep their own thread pool. With all of them at 8
# threads on 8 cores, about one insert in five stalled for ~26 ms in the first CPU test (Nov 30), which swamped
# the sub-millisecond index work being measured. So numpy BLAS runs on one thread (index work per update is a
# single-core number) and idle OpenMP threads sleep instead of spinning. faiss and torch keep OMP_NUM_THREADS.
export OPENBLAS_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
echo "host=$(hostname) cpus=${OMP_NUM_THREADS} account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"

LIMIT_ARGS=()
if [[ "${1:-600}" =~ ^[0-9]+$ ]]; then
  N_NOTES=${1:-600}
  DATA="${SCRATCH_ROOT}/tmp/cpu_test/data/synth_cpu"
  rm -rf "${DATA}" "${SCRATCH_ROOT}/tmp/cpu_test/data/_audit/synth_cpu"
  uv run --no-sync python -m mem27.data.synth --name synth_cpu --n-notes "${N_NOTES}" --seed 0 \
    --out "${SCRATCH_ROOT}/tmp/cpu_test/data" > /dev/null
  # the generator's default is 400 stream questions; a toy world needs far fewer, evenly thinned
  uv run --no-sync python - "${DATA}/questions_stream.jsonl" 60 <<'PY'
import sys
from pathlib import Path

path, keep = Path(sys.argv[1]), int(sys.argv[2])
lines = path.read_text().splitlines()
step = max(1, len(lines) // keep)
path.write_text("\n".join(lines[::step][:keep]) + "\n")
PY
else
  DATA="data/${1}"
  LIMIT_ARGS=(--limit-updates "${2:?LIMIT (number of updates) is required with a dataset name}")
fi
NAME=$(basename "${DATA}")
OUT="${SCRATCH_ROOT}/tmp/cpu_test/stream-${NAME}"
rm -rf "${OUT}"
date +"%T start"
echo "dataset=${DATA} base=$(wc -l < "${DATA}/notes.jsonl") updates=$(wc -l < "${DATA}/updates.jsonl") questions=$(wc -l < "${DATA}/questions_stream.jsonl") ${LIMIT_ARGS[*]:-}"
uv run --no-sync python scripts/stream_matrix.py --dataset "${DATA}" --matrix test --encoder model \
  --runs-dir "${OUT}" --measure-rebuild "${LIMIT_ARGS[@]}"
date +"%T matrix done"

uv run --no-sync python - "${OUT}" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
runs = sorted(p.parent for p in out.glob("*/maintenance.json"))
assert len(runs) == 8, f"expected 8 run directories, found {len(runs)}"
first = None
for run in runs:
    m = json.loads((run / "maintenance.json").read_text())
    for name in ("bundles.jsonl", "insert_traces.jsonl", "query_refresh.jsonl", "freshness.json", "env.json"):
        assert (run / name).exists(), f"{run.name}: {name} missing"
    limit = m["n_updates"]
    assert limit > 0 and m["n_questions"] > 0, run.name
    emb = m["embedding"]
    assert emb["dim"] == 1024, f"{run.name}: embedding width {emb['dim']} is not the real model's"
    if emb["updates_live"]:
        assert first is None and emb["updates_cached"] == 0 and emb["base_notes_live"] == m["n_base_notes"], run.name
        first = (run.name, emb["live_ms_per_update_note"], emb["base_batch_embed_ms_live"])
    else:
        assert emb["updates_cached"] == limit and emb["base_notes_precomputed"] == m["n_base_notes"], run.name
    if m["ann"] == "hnsw":
        health = [json.loads(line) for line in (run / "index_health.jsonl").read_text().splitlines()]
        assert len(health) >= 10 and health[-1]["ann_rebuilds"] >= 2, run.name
        print(f"{run.name}: recall@10 {health[0]['recall@10']:.4f} -> {health[-1]['recall@10']:.4f}")
assert first is not None, "no run computed the embeddings live"
print(f"embeddings computed live by {first[0]}: {first[1]:.1f} ms per update note, base batch {first[2] / 1000:.1f} s (CPU)")
report = json.loads((out / "stream_report.json").read_text())
assert len(report["runs"]) == 8 and len(report["h4"]) == 3 and len(report["index_health"]) == 1
print("output checks passed")
PY
cat "${OUT}/stream_report.md"
date +"%T done"
echo "stream CPU test finished OK"
