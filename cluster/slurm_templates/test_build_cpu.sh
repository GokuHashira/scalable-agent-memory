#!/bin/bash
# Pre-submission test for dataset_gpu.sbatch: the same single-process pipeline (scripts/run_dataset.py) on a
# small slice, on a standard node. Run from the repo root:
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:40:00 bash scripts/slurm/test_build_cpu.sh DS [N_SESSIONS]
# It copies the first N_SESSIONS sessions of the first history of data/DS (and up to 10 questions whose
# evidence lies inside them) into $SCRATCH_ROOT/tmp/cpu_test/DS, then builds every component with the real
# encoder on CPU, runs the six plans, and prints the recall and cascade tables. Python start-up and the model
# load take several minutes on a cold node, which is why the slice is small and the limit generous.

set -euo pipefail
DS=${1:?dataset name under data/, e.g. locomo}
N=${2:-4}

source "$(pwd)/scripts/slurm/zaratan_env.sh"
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_NO_SYNC=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
echo "host=$(hostname) cpus=${OMP_NUM_THREADS} account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"

SLICE="${SCRATCH_ROOT}/tmp/cpu_test/${DS}"
rm -rf "${SLICE}"
mkdir -p "${SLICE}"
uv run --no-sync python - "data/${DS}" "${SLICE}" "${N}" <<'PY'
import json
import sys
from pathlib import Path

src, dst, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
history, sessions = None, []
with (src / "notes.jsonl").open() as notes, (dst / "notes.jsonl").open("w") as out:
    for line in notes:
        row = json.loads(line)
        history = history or row["history_id"]
        if row["history_id"] != history:
            break
        if row["session_id"] not in sessions:
            if len(sessions) == n:
                continue
            sessions.append(row["session_id"])
        out.write(line)
kept = 0
with (src / "questions.jsonl").open() as questions, (dst / "questions.jsonl").open("w") as out:
    for line in questions:
        row = json.loads(line)
        gold = row["gold_session_ids"]
        if row["history_id"] == history and gold and set(gold) <= set(sessions) and kept < 10:
            out.write(line)
            kept += 1
print(f"slice: history={history} sessions={sessions} questions={kept}")
if kept == 0:
    sys.exit("slice has no questions; raise N_SESSIONS")
PY

# The 10-question slice may hold no dev question, so the test lets the cascade script derive a split; the real
# job passes --split-from with the dataset's own split.
date +"%T pipeline start"
uv run --no-sync python scripts/run_dataset.py --dataset "${SLICE}" --encoder model \
  --runs-dir "${SLICE}/runs" --out-prefix "${SLICE}/out"
ls "${SLICE}/runs" "${SLICE}/out"
date +"%T done"
echo "CPU test finished OK"
