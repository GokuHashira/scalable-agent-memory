#!/bin/bash
# Sourced by GPU job scripts: start the frozen-setup LLMs under vLLM on this job's GPU and stop them at exit.
# The servers live only as long as the job; nothing is left running.
#
#   source scripts/slurm/serve_llms.sh
#   start_llms reader judge        # any of: reader (Qwen3-8B), judge (gpt-oss-20b); ports are per job
#   ... use "${READER_URL}" / "${JUDGE_URL}" (OpenAI-compatible, .../v1) ...
#   stop_llms                      # also runs automatically when the job script exits
#
# gpt-oss-20b is a mixture-of-experts model: vLLM's _moe_C extension must be patched once for Zaratan's
# glibc 2.28 (patchelf --clear-symbol-version log2, then scripts/slurm/patch_glibc_verneed.py).
# Start-up time varies a lot with scratch-filesystem load: importing vLLM took 2 minutes in one job and
# 12.5 minutes in another on Nov 29, before any weights were read. Size job time limits for that.
# Both models fit one H100 (80 GB) together, each with a 0.46 share of GPU memory. On an A100 (40 GB)
# start one model per job with a share of about 0.85.

VLLM_ENV=${VLLM_ENV:-${SCRATCH_ROOT}/envs/vllm}
HUB=${HF_HOME}/hub
READER_NAME=Qwen/Qwen3-8B
JUDGE_NAME=openai/gpt-oss-20b
# Ports are derived from the job id: two jobs on the same node share 127.0.0.1, and with fixed ports one job
# silently talked to another job's server (Nov 29: job 24327443 used job 24327421's judge until it exited).
_PORT_BASE=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) * 2 ))
READER_PORT=${READER_PORT:-${_PORT_BASE}}
JUDGE_PORT=${JUDGE_PORT:-$(( _PORT_BASE + 1 ))}
READER_GPU_FRACTION=${READER_GPU_FRACTION:-0.46}
JUDGE_GPU_FRACTION=${JUDGE_GPU_FRACTION:-0.46}
# Stronger writer for the memory systems. Its weights are 65.5 GB in bf16, so it is served alone: start it, ingest,
# stop_llms, then start the reader and judge. It answers on the reader's port (the reader is not up then).
# 0.90 of an 81.5 GB H100 leaves about 7 GB for its KV cache (0.16 MB per token: about 43K tokens in flight)
# and about 8 GB outside vLLM for the embedder.
WRITER32_NAME=${WRITER32_NAME:-Qwen/Qwen3-32B}
WRITER32_GPU_FRACTION=${WRITER32_GPU_FRACTION:-0.90}
WRITER32_MAX_LEN=${WRITER32_MAX_LEN:-16384}
LLM_MAX_LEN=${LLM_MAX_LEN:-32768}
LLM_PIDS=()
# gpt-oss tokenises through openai_harmony, which downloads its vocabulary at start-up unless this points at a
# local copy (o200k_base.tiktoken, cl100k_base.tiktoken); compute nodes have no internet access.
export TIKTOKEN_ENCODINGS_BASE=${TIKTOKEN_ENCODINGS_BASE:-${SCRATCH_ROOT}/.cache/tiktoken_encodings}

LOCAL_ENV_DIR=/tmp/${USER}_mem27env   # fixed path: the archived virtual environment is not relocatable

use_local_env() {
  # Unpack the self-contained vLLM environment onto node-local disk and serve from there, so imports do not
  # read thousands of small files from scratch (12-14 minutes per process on Nov 29). Built by
  # build_local_env.sh; used only after test_local_env_cpu.sh has created the .ok marker. Any failure here
  # leaves VLLM_ENV on scratch, which is slow but works. Set LLM_LOCAL_ENV=0 to skip.
  local tar="${SCRATCH_ROOT}/envs/vllm_local.tar" ok="${SCRATCH_ROOT}/envs/vllm_local.ok"
  [[ "${LLM_LOCAL_ENV:-1}" == 1 && -f "${ok}" && -f "${tar}" ]] || return 0
  local began=${SECONDS}
  (
    flock 9
    if [[ ! -f "${LOCAL_ENV_DIR}/.unpacked" || "${tar}" -nt "${LOCAL_ENV_DIR}/.unpacked" ]]; then
      rm -rf "${LOCAL_ENV_DIR}"
      tar -C /tmp -xf "${tar}" && touch "${LOCAL_ENV_DIR}/.unpacked"
    fi
  ) 9> "/tmp/${USER}_mem27env.lock" || true
  if [[ -f "${LOCAL_ENV_DIR}/.unpacked" ]] && "${LOCAL_ENV_DIR}/vllm/bin/python" -c "import vllm._moe_C" 2>/dev/null; then
    VLLM_ENV=${LOCAL_ENV_DIR}/vllm
    echo "serve_llms: serving from node-local environment ${VLLM_ENV} (ready in $((SECONDS - began)) s)"
  else
    echo "serve_llms: node-local environment unavailable; serving from ${VLLM_ENV} on scratch" >&2
  fi
}

remove_local_env() {  # frees the node-local copy unless another of this user's jobs on the node may be using it
  [[ -n "${KEEP_LOCAL_ENV:-}" ]] && return 0   # set while one job swaps servers, so the copy is not unpacked twice
  [[ -d "${LOCAL_ENV_DIR}" ]] || return 0
  if [[ "$(squeue -h -u "${USER}" -w "$(hostname -s)" 2>/dev/null | wc -l)" -le 1 ]]; then
    rm -rf "${LOCAL_ENV_DIR}" "/tmp/${USER}_mem27env.lock"
  fi
}

_snapshot() {  # newest snapshot directory of a cached model
  local dir="${HUB}/models--${1//\//--}/snapshots"
  local snap
  snap=$(ls -1t "${dir}" 2>/dev/null | head -1)
  [[ -n "${snap}" ]] || { echo "serve_llms: model $1 is not in ${HUB}; download it first" >&2; return 1; }
  echo "${dir}/${snap}"
}

_serve() {  # name port fraction [max context length]
  local path
  path=$(_snapshot "$1") || return 1
  local log="logs/vllm_${SLURM_JOB_ID:-local}_$2.log"
  if curl -s -o /dev/null --max-time 5 "http://127.0.0.1:$2/v1/models"; then
    echo "serve_llms: port $2 already answers on $(hostname); refusing to start $1 next to a foreign server" >&2
    return 1
  fi
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${VLLM_ENV}/bin/vllm" serve "${path}" \
    --served-model-name "$1" --host 127.0.0.1 --port "$2" \
    --gpu-memory-utilization "$3" --max-model-len "${4:-${LLM_MAX_LEN}}" > "${log}" 2>&1 &
  LLM_PIDS+=($!)
  echo "serve_llms: starting $1 on port $2 (pid $!, log ${log})"
}

_wait_ready() {  # port name; up to LLM_READY_MINUTES (default 45), fails fast if the server process died
  local i
  for i in $(seq 1 $(( ${LLM_READY_MINUTES:-45} * 12 ))); do
    if curl -sf "http://127.0.0.1:$1/v1/models" > /dev/null 2>&1; then
      echo "serve_llms: $2 ready after $((i * 5)) s"
      return 0
    fi
    local pid
    for pid in "${LLM_PIDS[@]}"; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        echo "serve_llms: a server process exited before $2 was ready; last log lines:" >&2
        tail -q -n 30 logs/vllm_"${SLURM_JOB_ID:-local}"_*.log >&2
        return 1
      fi
    done
    sleep 5
  done
  echo "serve_llms: $2 not ready after ${LLM_READY_MINUTES:-45} minutes" >&2
  tail -n 30 "logs/vllm_${SLURM_JOB_ID:-local}_$1.log" >&2
  return 1
}

_llm_tree() {  # the given process ids and all their descendants
  local pid child
  for pid in "$@"; do
    echo "${pid}"
    for child in $(pgrep -P "${pid}" 2>/dev/null); do
      _llm_tree "${child}"
    done
  done
}

stop_llms() {  # never blocks: a server that ignores SIGTERM is killed after 20 s
  # Only this job's own servers and their children are touched. Killing by name ("vllm serve") would also kill
  # the servers of another of this user's jobs on the same node; that happened on Nov 30 (jobs 24333775/76).
  local pid i tree
  [[ ${#LLM_PIDS[@]} -eq 0 ]] && { remove_local_env; return 0; }
  tree=$(_llm_tree "${LLM_PIDS[@]}")   # collected before the parents die and their children are re-parented
  for pid in "${LLM_PIDS[@]}"; do
    kill "${pid}" 2>/dev/null || true
  done
  for i in $(seq 1 20); do
    local alive=0
    for pid in ${tree}; do
      kill -0 "${pid}" 2>/dev/null && alive=1
    done
    [[ ${alive} -eq 0 ]] && break
    sleep 1
  done
  for pid in ${tree}; do
    kill -9 "${pid}" 2>/dev/null || true
  done
  LLM_PIDS=()
  remove_local_env
}

start_llms() {
  # Servers are started one after another, each waiting until the previous one is ready, so two never profile
  # GPU memory at the same moment (Nov 29: started together, the second got a negative cache budget).
  # --gpu-memory-utilization is each server's own share of the whole GPU; vLLM refuses to start if less than
  # that share is free. Shares are therefore NOT cumulative (Nov 29: asking the second server for 0.92 failed
  # with 40.5 of 79.2 GiB free). Keep the shares of all servers in one job summing to under about 0.95.
  trap stop_llms EXIT
  [[ "${VLLM_ENV}" == "${LOCAL_ENV_DIR}/vllm" ]] || use_local_env
  local which name port share maxlen
  for which in "$@"; do
    case "${which}" in
      reader) name=${READER_NAME}; port=${READER_PORT}; share=${READER_GPU_FRACTION} ;;
      judge) name=${JUDGE_NAME}; port=${JUDGE_PORT}; share=${JUDGE_GPU_FRACTION} ;;
      writer32) name=${WRITER32_NAME}; port=${READER_PORT}; share=${WRITER32_GPU_FRACTION} ;;
      *) echo "serve_llms: unknown model '${which}' (expected reader, judge or writer32)" >&2; return 1 ;;
    esac
    maxlen=${LLM_MAX_LEN}
    [[ "${which}" == writer32 ]] && maxlen=${WRITER32_MAX_LEN}
    _serve "${name}" "${port}" "${share}" "${maxlen}" || return 1
    _wait_ready "${port}" "${which}" || return 1
    case "${which}" in
      reader) export READER_URL="http://127.0.0.1:${port}/v1" ;;
      judge) export JUDGE_URL="http://127.0.0.1:${port}/v1" ;;
      writer32) export WRITER32_URL="http://127.0.0.1:${port}/v1" ;;
    esac
    nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
  done
}
