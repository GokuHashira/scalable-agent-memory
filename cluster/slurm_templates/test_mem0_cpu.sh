#!/bin/bash
# Pre-submission test for mem0_gpu.sbatch on a standard node: unpack the node-local memory-system environment,
# then run the Mem0 adapter on the first 12 turns of one history with the real embedder (on CPU) against a fake
# OpenAI-compatible endpoint, offline. Checks the unpack, every import, the spaCy and BM25 assets, the Qdrant
# store, cost counting and bundle writing; the only thing it does not exercise is the real writer model.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=32G \
#        --time=00:30:00 bash scripts/slurm/test_mem0_cpu.sh DS
set -euo pipefail
DS=${1:?dataset name under data/}
source "$(pwd)/scripts/slurm/zaratan_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} TOKENIZERS_PARALLELISM=false
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
source scripts/slurm/memsys_env.sh
date +"%T unpack"
use_local_memsys
echo "python: ${MEMSYS_PY}"
OUT="${SCRATCH_ROOT}/tmp/cpu_test/mem0_${DS}"
rm -rf "${OUT}"
date +"%T adapter"
"${MEMSYS_PY}" - "data/${DS}" "${OUT}" <<'PY'
import json
import re
import sys

from mem27.baselines.common import FakeOpenAIServer
from mem27.baselines.mem0_frozen import main


def responder(messages):
    said = re.findall(r"\[[^\]]+\] ([A-Za-z]+: [^\n]{10,120})", messages[-1]["content"])
    return json.dumps({"memory": [{"text": said[-1] if said else messages[-1]["content"][-100:]}]})


with FakeOpenAIServer(responder, model="fake-writer") as server:
    report = main(["--dataset", sys.argv[1], "--out", sys.argv[2], "--base-url", server.url, "--encoder", "model",
                   "--limit-histories", "1", "--limit-turns", "12"])
    assert server.requests == 12, server.requests
rows = [json.loads(line) for line in open(sys.argv[2] + "/bundles.jsonl")]
assert report["total"]["memories_stored"] == 12 and report["total"]["failed_adds"] == 0, report["total"]
assert sum(bool(r["note_ids"]) for r in rows) > 0.9 * len(rows)
assert all(p.startswith("[memory] ") for r in rows for p in r["passages"])
print("bundles:", len(rows), "store:", report["vector_store"], "embedded texts per turn:", report["per_turn"]["embedded_texts_per_turn"])
PY
remove_local_memsys
date +"%T done"
echo "mem0 CPU test finished OK"
