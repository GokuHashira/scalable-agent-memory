#!/bin/bash
# Pre-submission test for amem_gpu.sbatch on a standard node: unpack the node-local A-Mem environment, then run
# the A-Mem adapter on the first 12 turns of one history with the real embedder (on CPU) against a fake
# OpenAI-compatible endpoint, offline, once per A-Mem code base (paper, library). Checks the unpack, every
# import without internet access, the embedder substitution, cost counting and bundle writing; the only thing
# it does not exercise is the real writer model (and with it the JSON-schema response format under vLLM).
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:30:00 bash scripts/slurm/test_amem_cpu.sh DS
set -euo pipefail
DS=${1:?dataset name under data/}
source "$(pwd)/scripts/slurm/zaratan_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} TOKENIZERS_PARALLELISM=false
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
source scripts/slurm/amem_env.sh
date +"%T unpack"
use_local_amem
echo "python: ${AMEM_PY}"
OUT="${SCRATCH_ROOT}/tmp/cpu_test/amem_${DS}"
rm -rf "${OUT}"
date +"%T adapter"
"${AMEM_PY}" - "data/${DS}" "${OUT}" <<'PY'
import json
import sys

from mem27.baselines.amem_frozen import fake_writer, main
from mem27.baselines.common import FakeOpenAIServer

TURNS = 12
turn_ids = {json.loads(line)["note_id"] for line in open(sys.argv[1] + "/notes.jsonl")}
for impl, calls in (("paper", 2 * TURNS), ("library", TURNS - 1)):
    out = f"{sys.argv[2]}/{impl}"
    with FakeOpenAIServer(fake_writer, model="fake-writer") as server:
        report = main(["--dataset", sys.argv[1], "--out", out, "--base-url", server.url, "--encoder", "model",
                       "--impl", impl, "--limit-histories", "1", "--limit-turns", str(TURNS)])
        assert server.requests == calls, (impl, server.requests)
    total = report["total"]
    rows = [json.loads(line) for line in open(out + "/bundles.jsonl")]
    assert total["llm_calls"] == calls and total["notes_stored"] == TURNS and total["failed_adds"] == 0, total
    assert total["llm_errors"] == 0 and total["unusable_replies"] == 0 and total["links_added"] == TURNS - 1, total
    assert total["embedded_texts"] == 2 * TURNS - 1 and total["llm_prompt_tokens"] > 0, total
    assert report["failed_retrievals"] == 0 and all(r["note_ids"] for r in rows)
    assert all(set(r["note_ids"]) <= turn_ids and r["total_tokens"] <= 2048 for r in rows)
    assert all(p.startswith("[memory] ") for r in rows for p in r["passages"])
    print(f"{impl}: commit {report['amem']['commit']}, encoder {report['encoder']}, bundles {len(rows)}, "
          f"LLM calls per turn {report['per_turn']['llm_calls_per_turn']:.2f}, "
          f"prompt tokens per call {total['llm_prompt_tokens'] / calls:.0f} (fake endpoint counts words), "
          f"embedded texts per turn {report['per_turn']['embedded_texts_per_turn']:.2f}, "
          f"links {total['links_added']}, neighbour updates {total['neighbor_updates']}", flush=True)
PY

# The writer preflight the job runs before the long ingest (amem_preflight in amem_env.sh): it must pass with a
# writer that answers properly and stop with a non-zero status when the writer returns unusable output.
date +"%T preflight check"
serve() {  # serve good|bad -> sets WRITER_URL and FAKE_PID
  local url_file="${SCRATCH_ROOT}/tmp/cpu_test/amem_fake_url_$$_$1"
  rm -f "${url_file}"
  "${AMEM_PY}" - "$1" "${url_file}" <<'PY' &
import sys
import time

from mem27.baselines.amem_frozen import fake_writer
from mem27.baselines.common import FakeOpenAIServer

responder = fake_writer if sys.argv[1] == "good" else (lambda messages: '{"keywords": ["cut off mid')
with FakeOpenAIServer(responder, model="fake-writer") as server:
    open(sys.argv[2], "w").write(server.url)
    time.sleep(3600)
PY
  FAKE_PID=$!
  for _ in $(seq 300); do [[ -s "${url_file}" ]] && break; sleep 1; done
  WRITER_URL=$(cat "${url_file}")
}
trap 'kill ${FAKE_PID:-0} 2>/dev/null || true; remove_local_amem' EXIT
export PREFLIGHT_ENCODER=stub
IMPL=paper
JOB=${SLURM_JOB_ID:-0}
serve good
SLURM_JOB_ID="${JOB}_good"
( amem_preflight ) || { echo "TEST FAILED: good writer was rejected" >&2; exit 1; }
kill ${FAKE_PID}; wait ${FAKE_PID} 2>/dev/null || true
serve bad
SLURM_JOB_ID="${JOB}_bad"
if ( amem_preflight ); then echo "TEST FAILED: bad writer was accepted" >&2; exit 1; fi
echo "bad writer correctly rejected"
kill ${FAKE_PID}; wait ${FAKE_PID} 2>/dev/null || true
SLURM_JOB_ID=${JOB}
rm -rf runs/_preflight/amem_paper_"${JOB}"_good* runs/_preflight/amem_paper_"${JOB}"_bad*

remove_local_amem
date +"%T done"
echo "amem CPU test finished OK"
