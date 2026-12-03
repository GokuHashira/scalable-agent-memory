#!/bin/bash
# Sourced by jobs that run a third-party memory system (Mem0, ...). Sets MEMSYS_PY to a Python that has those
# libraries, preferring a node-local copy unpacked from ${SCRATCH_ROOT}/envs/memsys_local.tar (built by
# build_local_memsys.sh) over the slow scratch environment, and exports the offline settings they need.
#
#   source scripts/slurm/memsys_env.sh
#   "${MEMSYS_PY}" scripts/run_mem0_frozen.py ...
#   remove_local_memsys          # at the end of the job

MEMSYS_LOCAL_DIR=/tmp/${USER}_memsysenv
MEMSYS_PY=${SCRATCH_ROOT}/envs/memsys/bin/python
export MEM0_TELEMETRY=False                                       # Mem0 phones home unless told not to
export FASTEMBED_CACHE_PATH=${SCRATCH_ROOT}/.cache/fastembed      # Mem0's BM25 encoder files, pre-downloaded
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

use_local_memsys() {
  local tar="${SCRATCH_ROOT}/envs/memsys_local.tar"
  [[ "${MEMSYS_LOCAL_ENV:-1}" == 1 && -f "${tar}" ]] || return 0
  local began=${SECONDS}
  (
    flock 9
    if [[ ! -f "${MEMSYS_LOCAL_DIR}/.unpacked" || "${tar}" -nt "${MEMSYS_LOCAL_DIR}/.unpacked" ]]; then
      rm -rf "${MEMSYS_LOCAL_DIR}"
      tar -C /tmp -xf "${tar}" && touch "${MEMSYS_LOCAL_DIR}/.unpacked"
    fi
  ) 9> "/tmp/${USER}_memsysenv.lock" || true
  if [[ -f "${MEMSYS_LOCAL_DIR}/.unpacked" ]] && "${MEMSYS_LOCAL_DIR}/memsys/bin/python" -c "import mem0, spacy" 2>/dev/null; then
    MEMSYS_PY=${MEMSYS_LOCAL_DIR}/memsys/bin/python
    echo "memsys_env: using node-local environment ${MEMSYS_PY} (ready in $((SECONDS - began)) s)"
  else
    echo "memsys_env: node-local environment unavailable; using ${MEMSYS_PY} on scratch" >&2
  fi
}

remove_local_memsys() {  # frees the node-local copy unless another of this user's jobs on the node may use it
  [[ -d "${MEMSYS_LOCAL_DIR}" ]] || return 0
  if [[ "$(squeue -h -u "${USER}" -w "$(hostname -s)" 2>/dev/null | wc -l)" -le 1 ]]; then
    rm -rf "${MEMSYS_LOCAL_DIR}" "/tmp/${USER}_memsysenv.lock"
  fi
}
