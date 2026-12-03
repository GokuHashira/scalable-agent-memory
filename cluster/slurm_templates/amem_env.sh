#!/bin/bash
# Sourced by jobs that run A-Mem (mem27.baselines.amem_frozen). Sets AMEM_PY to a Python that has A-Mem,
# preferring a node-local copy unpacked from ${SCRATCH_ROOT}/envs/amem_local.tar (built by build_local_amem.sh)
# over the slow scratch environment, and exports the offline settings A-Mem's dependencies need.
#
#   source scripts/slurm/amem_env.sh
#   "${AMEM_PY}" scripts/run_amem_frozen.py ...
#   remove_local_amem            # at the end of the job
#
# The paper code (memory_layer.py) is found by the adapter in <environment>/amem_paper, so it follows AMEM_PY.

AMEM_LOCAL_DIR=/tmp/${USER}_amemenv
AMEM_PY=${SCRATCH_ROOT}/envs/amem/bin/python
export LITELLM_LOCAL_MODEL_COST_MAP=True                    # litellm fetches a price table from GitHub at import
export ANONYMIZED_TELEMETRY=False                           # ChromaDB reports usage unless told not to
export NLTK_DATA=${SCRATCH_ROOT}/.cache/nltk_data           # punkt, pre-downloaded (not used on our code paths)
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

use_local_amem() {
  local tar="${SCRATCH_ROOT}/envs/amem_local.tar"
  [[ "${AMEM_LOCAL_ENV:-1}" == 1 && -f "${tar}" ]] || return 0
  local began=${SECONDS}
  (
    flock 9
    if [[ ! -f "${AMEM_LOCAL_DIR}/.unpacked" || "${tar}" -nt "${AMEM_LOCAL_DIR}/.unpacked" ]]; then
      rm -rf "${AMEM_LOCAL_DIR}"
      tar -C /tmp -xf "${tar}" && touch "${AMEM_LOCAL_DIR}/.unpacked"
    fi
  ) 9> "/tmp/${USER}_amemenv.lock" || true
  if [[ -f "${AMEM_LOCAL_DIR}/.unpacked" && -f "${AMEM_LOCAL_DIR}/amem/amem_paper/memory_layer.py" ]] \
     && "${AMEM_LOCAL_DIR}/amem/bin/python" -c "import agentic_memory.memory_system, chromadb" 2>/dev/null; then
    AMEM_PY=${AMEM_LOCAL_DIR}/amem/bin/python
    echo "amem_env: using node-local environment ${AMEM_PY} (ready in $((SECONDS - began)) s)"
  else
    echo "amem_env: node-local environment unavailable; using ${AMEM_PY} on scratch" >&2
  fi
}

remove_local_amem() {  # frees the node-local copy unless another of this user's jobs on the node may use it
  [[ -d "${AMEM_LOCAL_DIR}" ]] || return 0
  if [[ "$(squeue -h -u "${USER}" -w "$(hostname -s)" 2>/dev/null | wc -l)" -le 1 ]]; then
    rm -rf "${AMEM_LOCAL_DIR}" "/tmp/${USER}_amemenv.lock"
  fi
}

amem_preflight() {  # needs AMEM_PY, DS, IMPL, WRITER_URL, SLURM_JOB_ID; optional AMEM_ARGS, PREFLIGHT_ENCODER
  # Preflight on the real writer: 20 turns of one history. Stops the job before the long ingest if this writer
  # cannot answer A-Mem's prompts in the form A-Mem parses (request errors, unparseable replies, failed adds).
  local pre="runs/_preflight/amem_${IMPL}_${SLURM_JOB_ID}"
  mkdir -p runs/_preflight
  date +"%T preflight (20 turns)"
  # shellcheck disable=SC2086  # AMEM_ARGS is a list of options
  "${AMEM_PY}" scripts/run_amem_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" --impl "${IMPL}" \
    --encoder "${PREFLIGHT_ENCODER:-model}" --concurrency 1 --limit-histories 1 --limit-turns 20 --out "${pre}" \
    ${AMEM_ARGS:-} > "${pre}.log" 2>&1 || { tail -n 20 "${pre}.log" >&2; echo "PREFLIGHT CRASHED" >&2; exit 5; }
  "${AMEM_PY}" - "${pre}/maintenance.json" <<'PY' || exit 5
import json
import sys

total = json.load(open(sys.argv[1]))["total"]
bad = total["failed_adds"] + total["llm_errors"] + total["unusable_replies"]
print(f"preflight: {total['llm_calls']:.0f} LLM calls, {total['notes_stored']} notes, {total['links_added']} links, "
      f"{total['neighbor_updates']} neighbour updates, {total['failed_adds']} failed adds, "
      f"{total['llm_errors']} LLM errors, {total['unusable_replies']} unusable replies", flush=True)
if total["notes_stored"] == 0 or total["llm_calls"] == 0 or bad > 5:
    sys.exit("PREFLIGHT FAILED: this writer does not produce replies A-Mem can use")
PY
}
