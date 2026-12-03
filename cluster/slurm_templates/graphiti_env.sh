#!/bin/bash
# Sourced by jobs that run Graphiti. Sets GRAPHITI_PY to a Python that has graphiti-core, preferring a node-local
# copy unpacked from ${SCRATCH_ROOT}/envs/graphiti_local.tar (built by build_local_graphiti.sh) over the slow
# scratch environment, and exports the offline settings it needs.
#
#   source scripts/slurm/graphiti_env.sh
#   use_local_graphiti
#   "${GRAPHITI_PY}" scripts/run_graphiti_frozen.py ...
#   remove_local_graphiti        # at the end of the job

GRAPHITI_LOCAL_DIR=/tmp/${USER}_graphitienv
GRAPHITI_PY=${SCRATCH_ROOT}/envs/graphiti/bin/python
export GRAPHITI_TELEMETRY_ENABLED=false                          # Graphiti phones home (PostHog) unless told not to
export PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

use_local_graphiti() {
  local tar="${SCRATCH_ROOT}/envs/graphiti_local.tar"
  [[ "${GRAPHITI_LOCAL_ENV:-1}" == 1 && -f "${tar}" ]] || return 0
  local began=${SECONDS}
  (
    flock 9
    if [[ ! -f "${GRAPHITI_LOCAL_DIR}/.unpacked" || "${tar}" -nt "${GRAPHITI_LOCAL_DIR}/.unpacked" ]]; then
      rm -rf "${GRAPHITI_LOCAL_DIR}"
      tar -C /tmp -xf "${tar}" && touch "${GRAPHITI_LOCAL_DIR}/.unpacked"
    fi
  ) 9> "/tmp/${USER}_graphitienv.lock" || true
  if [[ -f "${GRAPHITI_LOCAL_DIR}/.unpacked" ]] && "${GRAPHITI_LOCAL_DIR}/graphiti/bin/python" -c "import graphiti_core, relate" 2>/dev/null; then
    GRAPHITI_PY=${GRAPHITI_LOCAL_DIR}/graphiti/bin/python
    echo "graphiti_env: using node-local environment ${GRAPHITI_PY} (ready in $((SECONDS - began)) s)"
  else
    echo "graphiti_env: node-local environment unavailable; using ${GRAPHITI_PY} on scratch" >&2
  fi
}

remove_local_graphiti() {  # frees the node-local copy unless another of this user's jobs on the node may use it
  [[ -d "${GRAPHITI_LOCAL_DIR}" ]] || return 0
  if [[ "$(squeue -h -u "${USER}" -w "$(hostname -s)" 2>/dev/null | wc -l)" -le 1 ]]; then
    rm -rf "${GRAPHITI_LOCAL_DIR}" "/tmp/${USER}_graphitienv.lock"
  fi
}
