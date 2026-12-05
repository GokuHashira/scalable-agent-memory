#!/bin/bash
# Pre-submission test for graphiti_gpu.sbatch on a standard node: unpack the node-local Graphiti environment, then
# run the Graphiti adapter on the first 12 turns of one history with the real embedder (on CPU) and the real graph
# database (Relate, in memory) against a fake OpenAI-compatible writer that answers every Graphiti prompt with
# schema-valid JSON, offline. Then runs the preflight (graphiti_preflight.sh) twice against fake writers: a good one
# must pass, an unusable one must stop the job. Not exercised: the real writer model (Qwen3-8B under vLLM) and the GPU.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:40:00 bash scripts/slurm/test_graphiti_cpu.sh DS
set -euo pipefail
DS=${1:?dataset name under data/}
source "$(pwd)/scripts/slurm/zaratan_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} TOKENIZERS_PARALLELISM=false
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
source scripts/slurm/graphiti_env.sh
date +"%T unpack"
use_local_graphiti
trap 'kill ${FAKE_PID:-0} 2>/dev/null || true; remove_local_graphiti' EXIT
echo "python: ${GRAPHITI_PY}"
OUT="${SCRATCH_ROOT}/tmp/cpu_test/graphiti_${DS}"
rm -rf "${OUT}"
date +"%T adapter (12 turns, real embedder, fake writer)"
"${GRAPHITI_PY}" - "data/${DS}" "${OUT}" <<'PY'
import json
import sys
from collections import Counter

from mem27.baselines.common import FakeOpenAIServer, load_histories
from mem27.baselines.graphiti_frozen import main
from tests.test_graphiti_frozen import graphiti_responder

kinds = Counter()


def responder(messages):
    text = graphiti_responder(messages)
    kinds[next(iter(json.loads(text)))] += 1
    return text


with FakeOpenAIServer(responder, model="fake-writer") as server:
    report = main(["--dataset", sys.argv[1], "--out", sys.argv[2], "--base-url", server.url, "--encoder", "model",
                   "--limit-histories", "1", "--limit-turns", "12"])
    requests = server.requests
notes, questions = load_histories(__import__("pathlib").Path(sys.argv[1]))
history = sorted(notes)[0]
real = {n.note_id for n in notes[history][:12]}
rows = [json.loads(line) for line in open(sys.argv[2] + "/bundles.jsonl")]
total = report["total"]
assert [r["question_id"] for r in rows] == [q["question_id"] for q in questions[history]], "a bundle per question"
assert all(set(r["note_ids"]) <= real for r in rows), "note ids must be real turn ids of the ingested turns"
assert all(r["total_tokens"] <= 2048 and len(r["note_ids"]) <= 20 for r in rows), "budget"
assert sum(bool(r["note_ids"]) for r in rows) > 0.9 * len(rows), "most bundles non-empty"
assert total["episodes_stored"] == 12 and total["failed_episodes"] == 0 and total["unusable_responses"] == 0, total
assert total["llm_calls"] == requests > 0 and total["llm_prompt_tokens"] > 0 and total["embedded_texts"] > 0, total
assert total["entities"] > 0 and total["facts_extracted"] > 0, total
assert not any("error" in r["trace"] for r in rows), [r["trace"] for r in rows if "error" in r["trace"]][:2]
alt = [json.loads(line) for line in open(sys.argv[2] + "/memory_only/bundles.jsonl")]
assert [r["question_id"] for r in alt] == [r["question_id"] for r in rows], "memory-only variant complete"
assert all(p.startswith("[memory] ") for r in alt for p in r["passages"]) and all(r["total_tokens"] <= 2048 for r in alt)
kind_counts = Counter(k for r in rows for k in r["trace"]["kinds"])
print("history", history, "bundles", len(rows), "passage kinds", dict(kind_counts))
print("prompt types answered", dict(kinds))
print("per turn", json.dumps({k: round(v, 2) for k, v in report["per_turn"].items()}))
print("LLM calls per episode %.2f, prompt tokens per call (whitespace words) %.0f, completion words per call %.0f" % (
    total["llm_calls"] / 12, total["llm_prompt_tokens"] / total["llm_calls"], total["llm_completion_tokens"] / total["llm_calls"]))
PY

serve() {  # serve good|bad -> sets WRITER_URL
  local url_file="${SCRATCH_ROOT}/tmp/cpu_test/fake_url_$$_$1"
  mkdir -p "$(dirname "${url_file}")"; rm -f "${url_file}"
  "${GRAPHITI_PY}" - "$1" "${url_file}" <<'PY' &
import sys, time
from mem27.baselines.common import FakeOpenAIServer
from tests.test_graphiti_frozen import graphiti_responder

bad = lambda messages: '{"edges": [ cut off'
with FakeOpenAIServer({"good": graphiti_responder, "bad": bad}[sys.argv[1]], model="fake-writer") as server:
    open(sys.argv[2], "w").write(server.url)
    time.sleep(3600)
PY
  FAKE_PID=$!
  for _ in $(seq 120); do [[ -s "${url_file}" ]] && break; sleep 1; done
  WRITER_URL=$(cat "${url_file}")
}
export PREFLIGHT_ENCODER=stub PREFLIGHT_TURNS=${PREFLIGHT_TURNS_TEST:-20}
SLURM_JOB_ID=${SLURM_JOB_ID:-0}
JOB=${SLURM_JOB_ID}

date +"%T preflight with a good writer (must pass)"
serve good
SLURM_JOB_ID="${JOB}_good"
( source scripts/slurm/graphiti_preflight.sh ) || { echo "TEST FAILED: good writer was rejected" >&2; exit 1; }
kill ${FAKE_PID}; wait ${FAKE_PID} 2>/dev/null || true

date +"%T preflight with an unusable writer (must stop)"
serve bad
SLURM_JOB_ID="${JOB}_bad"
export PREFLIGHT_TURNS=6   # every bad reply is retried by Graphiti with back-off; a few turns are enough
if ( source scripts/slurm/graphiti_preflight.sh ); then echo "TEST FAILED: bad writer was accepted" >&2; exit 1; fi
echo "bad writer correctly rejected"
kill ${FAKE_PID} 2>/dev/null; wait ${FAKE_PID} 2>/dev/null || true
date +"%T done"
echo "graphiti CPU test finished OK"
