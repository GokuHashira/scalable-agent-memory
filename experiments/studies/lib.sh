# Helpers sourced by task scripts (after env_nexus.sh). Tasks run inside worker.sbatch with
# CUDA_VISIBLE_DEVICES, SLOT_PORT (3 free ports from here), LOCAL (node-local dir) and TASK_NAME set.
set -euo pipefail
cd "$REPO"
# Models load straight from the NFS cache ($B/hf): node-local /scratch0 fills up (shared) and the HF cache keeps
# weights in a shared hub/blobs store behind symlinks. Earlier partial node-local copies are removed here.
rm -rf "/scratch0/$USER/m27v" 2>/dev/null || true
SLOT_PORT=${SLOT_PORT:-21000}
# start_vllm runs inside $(...), so server pids go to a file, not a shell array
PIDFILE=/tmp/m27v_vllm_${USER}_${SLURM_JOB_ID:-x}_${SLOT_PORT}.pids

kill_port_servers() {  # servers left on this slot's ports by an earlier task (same slot = same GPU)
  local port pid
  for port in $SLOT_PORT $((SLOT_PORT + 1)) $((SLOT_PORT + 2)); do
    for pid in $(pgrep -u "$USER" -f "vllm serve .*--port $port( |$)" 2>/dev/null); do
      kill -TERM -- -"$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    done
  done
  for _ in $(seq 1 30); do
    pgrep -u "$USER" -f "vllm serve .*--port ($SLOT_PORT|$((SLOT_PORT + 1))|$((SLOT_PORT + 2)))( |$)" >/dev/null || break
    sleep 2
  done
  pkill -9 -u "$USER" -f "vllm serve .*--port ($SLOT_PORT|$((SLOT_PORT + 1))|$((SLOT_PORT + 2)))( |$)" 2>/dev/null || true
  sleep 3
}
if [ -z "${M27V_LIB_LOADED:-}" ]; then kill_port_servers; rm -f "$PIDFILE"; fi
export M27V_LIB_LOADED=1

local_models() {  # copy model snapshots to node-local disk once per node (flock-serialised)
  mkdir -p "$LOCAL/hf/hub"
  local m d
  for m in "$@"; do
    d="models--${m//\//--}"
    ( flock 9
      if [ ! -f "$LOCAL/hf/hub/$d/.complete" ]; then
        stamp "copy $m to $LOCAL"
        rsync -aL "$B/hf/hub/$d" "$LOCAL/hf/hub/" && touch "$LOCAL/hf/hub/$d/.complete"
      fi
    ) 9>"$LOCAL/hf/.lock.$d"
  done
}

start_vllm() {  # start_vllm <model> <port> <gpu_mem_util> <max_model_len> [extra args...]; echoes base URL
  local model=$1 port=$2 util=$3 maxlen=$4; shift 4
  local ngpu; ngpu=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
  if (( ngpu > 1 )); then set -- "$@" --tensor-parallel-size "$ngpu"; fi
  local log="$B/logs/tasks/${TASK_NAME%.task}.vllm.$port.log"
  HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 \
    setsid "$B/envs/vllm/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
      --gpu-memory-utilization "$util" --max-model-len "$maxlen" --seed 0 \
      --disable-log-requests "$@" > "$log" 2>&1 &
  local pid=$!
  echo "$pid" >> "$PIDFILE"
  local url="http://127.0.0.1:$port/v1" t=0
  until curl -sf "$url/models" >/dev/null 2>&1; do
    sleep 10; t=$((t + 10))
    if ! kill -0 "$pid" 2>/dev/null; then echo "vLLM for $model died; see $log" >&2; tail -30 "$log" >&2; return 1; fi
    (( t < 1500 )) || { echo "vLLM for $model not up after ${t}s" >&2; return 1; }
  done
  stamp "vLLM $model up at $url after ${t}s" >&2
  echo "$url"
}

stop_vllm() {
  local p
  for p in $(cat "$PIDFILE" 2>/dev/null); do kill -TERM -- -"$p" 2>/dev/null || kill -TERM "$p" 2>/dev/null || true; done
  rm -f "$PIDFILE"
  kill_port_servers   # waits until the processes are gone, so the GPU memory is free for the next server
}
# gpt-oss-20b judge on one GPU where it fits (it returns empty text under tensor parallel on A4000 pairs)
judge_up() {  # judge_up <port>; echoes base URL
  local g=${CUDA_VISIBLE_DEVICES:-0} per
  per=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${g%%,*} | sed -n 1p)
  if [[ "$g" != *,* ]]; then start_vllm openai/gpt-oss-20b "$1" 0.88 12288
  elif (( per >= 20000 )); then CUDA_VISIBLE_DEVICES=${g%%,*} start_vllm openai/gpt-oss-20b "$1" 0.88 12288
  else start_vllm openai/gpt-oss-20b "$1" 0.85 8192 --enforce-eager --disable-custom-all-reduce; fi
}

trap stop_vllm EXIT

gpu_mem_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | sed -n 1p; }
