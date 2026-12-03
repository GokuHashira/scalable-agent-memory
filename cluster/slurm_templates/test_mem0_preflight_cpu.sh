#!/bin/bash
# Pre-submission test for the writer preflight in mem0_gpu.sbatch, on a standard node: runs the very file the
# job sources against a fake endpoint, once with a writer that answers properly (must pass) and once with a
# writer that returns unusable output (must stop with a non-zero status).
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:30:00 bash scripts/slurm/test_mem0_preflight_cpu.sh DS
set -euo pipefail
DS=${1:?dataset name under data/}
source "$(pwd)/scripts/slurm/zaratan_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} TOKENIZERS_PARALLELISM=false
source scripts/slurm/memsys_env.sh
use_local_memsys
trap 'kill ${FAKE_PID:-0} 2>/dev/null || true; remove_local_memsys' EXIT
serve() {  # serve good|bad -> sets WRITER_URL
  local url_file="${SCRATCH_ROOT}/tmp/cpu_test/fake_url_$$_$1"
  mkdir -p "$(dirname "${url_file}")"; rm -f "${url_file}"
  "${MEMSYS_PY}" - "$1" "${url_file}" <<'PY' &
import json, re, sys, time
from mem27.baselines.common import FakeOpenAIServer

def good(messages):
    said = re.findall(r"\[[^\]]+\] ([A-Za-z]+: [^\n]{10,120})", messages[-1]["content"])
    return json.dumps({"memory": [{"text": said[-1] if said else messages[-1]["content"][-100:]}]})

def bad(messages):
    return '{"memory": [{"text": "cut off mid'

served = [0]

def dying(messages):  # answers three requests, then the server process disappears
    served[0] += 1
    if served[0] > 3:
        import os
        os._exit(0)
    return good(messages)

with FakeOpenAIServer({"good": good, "bad": bad, "dying": dying}[sys.argv[1]], model="fake-writer") as server:
    open(sys.argv[2], "w").write(server.url)
    time.sleep(3600)
PY
  FAKE_PID=$!
  for _ in $(seq 120); do [[ -s "${url_file}" ]] && break; sleep 1; done
  WRITER_URL=$(cat "${url_file}")
}
export PREFLIGHT_ENCODER=stub
SLURM_JOB_ID=${SLURM_JOB_ID:-0}

serve good
SLURM_JOB_ID="${SLURM_JOB_ID}_good"
( source scripts/slurm/mem0_preflight.sh ) || { echo "TEST FAILED: good writer was rejected" >&2; exit 1; }
# Second pass over the same output directory must reuse the saved history instead of ingesting again.
( source scripts/slurm/mem0_preflight.sh ) | tee "${SCRATCH_ROOT}/tmp/cpu_test/preflight_second_$$.log"
grep -q "reused from checkpoint" "${SCRATCH_ROOT}/tmp/cpu_test/preflight_second_$$.log" \
  || { echo "TEST FAILED: checkpoint was not reused" >&2; exit 1; }
echo "checkpoint reused"
kill ${FAKE_PID}; wait ${FAKE_PID} 2>/dev/null || true

serve bad
SLURM_JOB_ID="${SLURM_JOB_ID%_good}_bad"
if ( source scripts/slurm/mem0_preflight.sh ); then echo "TEST FAILED: bad writer was accepted" >&2; exit 1; fi
echo "bad writer correctly rejected"
kill ${FAKE_PID} 2>/dev/null; wait ${FAKE_PID} 2>/dev/null || true

# A writer that disappears mid-ingest must stop the adapter with an error, not produce a history of failed adds.
serve dying
set +e
"${MEMSYS_PY}" scripts/run_mem0_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" --model fake-writer \
  --encoder stub --concurrency 1 --limit-histories 1 --limit-turns 60 \
  --out "${SCRATCH_ROOT}/tmp/cpu_test/mem0_dying_$$" > "${SCRATCH_ROOT}/tmp/cpu_test/mem0_dying_$$.log" 2>&1
STATUS=$?
set -e
grep -q "adds failed in a row" "${SCRATCH_ROOT}/tmp/cpu_test/mem0_dying_$$.log" && [[ ${STATUS} -ne 0 ]] \
  || { tail -n 15 "${SCRATCH_ROOT}/tmp/cpu_test/mem0_dying_$$.log" >&2; echo "TEST FAILED: dead writer not detected" >&2; exit 1; }
[[ ! -e "${SCRATCH_ROOT}/tmp/cpu_test/mem0_dying_$$/partial/"*.json ]] || { echo "TEST FAILED: checkpoint written for a failed history" >&2; exit 1; }
echo "dead writer detected, no checkpoint written"
echo "mem0 preflight CPU test finished OK"
