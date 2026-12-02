#!/bin/bash
#SBATCH --job-name=m27v_wrk
#SBATCH --output=/fs/nexus-projects/megascenesdata/mem27_v/logs/workers/%x-%j.out
#SBATCH --signal=B:TERM@300
#SBATCH --requeue
# Pull-based GPU worker. Account / partition / QoS / GPUs / time are given on the sbatch command line (submit.sh),
# so the same worker runs on vulcan-ampere (vulcan-high/medium/default and the -h200 QoS), tron (high/medium/
# default), vulcan-scavenger and scavenger.
#
# One slot per allocated GPU. A slot claims a task from $B/queue/pending by an atomic rename into running/,
# runs it on its GPU, and moves it to done/ or failed/. A task declares, in its header,
#   # GPU_MEM_MIN=<MiB>   smallest GPU it fits on (0 = any)
#   # HOURS=<h>           expected run time; a slot only claims it if the job has that much time left (x1.25)
#   # AFTER=<t1> <t2>     task names that must be in done/ first
# On SIGTERM (time limit or pre-emption) running tasks are killed and put back in pending/; every task is
# written to resume (LLM response caches, per-history checkpoints, skip-if-exists).
set -uo pipefail
source /fs/nexus-projects/megascenesdata/mem27_v/nexus/env_nexus.sh
Q=$B/queue
mkdir -p $Q/{pending,running,done,failed} $B/logs/tasks $B/logs/workers
JOB=${SLURM_JOB_ID:-local$$}
END=$(date -d "$(squeue -h -j "$JOB" -o %e 2>/dev/null | sed 's/T/ /')" +%s 2>/dev/null || echo $(( $(date +%s) + 86400 )))
mapfile -t GPUS < <(nvidia-smi --query-gpu=index,memory.total,name --format=csv,noheader,nounits)
stamp "worker start: ${#GPUS[@]} GPU(s): ${GPUS[*]}  partition=${SLURM_JOB_PARTITION:-?} qos=${SLURM_JOB_QOS:-?} end=$(date -d @$END '+%F %T')"

# node-local copy of the models (vLLM should not read weights from NFS)
export LOCAL=/scratch0/$USER/m27v
mkdir -p $LOCAL 2>/dev/null || export LOCAL=/tmp/$USER/m27v
mkdir -p $LOCAL

header() { sed -n "s/^# $2=\(.*\)$/\1/p" "$1" | head -1; }

claim() {  # claim <gpu_mem_MiB>  -> prints claimed path or nothing
  local mem=$1 left=$(( END - $(date +%s) )) t need hrs
  for t in $(ls -1 $Q/pending/ 2>/dev/null | sort); do
    need=$(header "$Q/pending/$t" GPU_MEM_MIN); need=${need:-0}
    hrs=$(header "$Q/pending/$t" HOURS); hrs=${hrs:-1}
    (( mem >= need )) || continue
    (( left > $(python3 -c "print(int($hrs*3600*1.25)+300)") )) || continue
    # long tasks that cannot resume mid-history stay off pre-emptible partitions
    if [ "$(header "$Q/pending/$t" NO_PREEMPT)" = 1 ] && [[ "${SLURM_JOB_PARTITION:-}" == *scavenger* ]]; then continue; fi
    local dep ok=1
    for dep in $(header "$Q/pending/$t" AFTER); do [ -f "$Q/done/$dep" ] || { ok=0; break; }; done
    (( ok )) || continue
    if mv "$Q/pending/$t" "$Q/running/$t.$JOB.$SLOT" 2>/dev/null; then echo "$Q/running/$t.$JOB.$SLOT"; return; fi
  done
}

slot() {  # slot <i> <gpu_index> <mem>
  SLOT=$1; local gpu=$2 mem=$3 idle=0 f name rc
  while true; do
    f=$(claim "$mem")
    if [ -z "$f" ]; then
      idle=$((idle + 1))
      # nothing fits now: leave after IDLE_MAX idle minutes so the GPU goes back to the queue
      (( idle >= ${IDLE_MAX:-90} )) && { stamp "slot $SLOT idle, exiting"; return; }
      sleep 60; continue
    fi
    idle=0; name=$(basename "$f" | sed "s/\.$JOB\.$SLOT$//")
    stamp "slot $SLOT gpu $gpu: start $name"
    CUDA_VISIBLE_DEVICES=$gpu SLOT_PORT=$((20000 + (JOB % 2000) * 10 + SLOT * 3)) TASK_NAME=$name \
      setsid bash "$f" >> "$B/logs/tasks/${name%.task}.log" 2>&1 &
    echo $! > "$Q/running/.pid.$JOB.$SLOT"
    wait $!; rc=$?
    rm -f "$Q/running/.pid.$JOB.$SLOT"
    [ -f "$f" ] || continue   # put back by the TERM handler
    if [ $rc -eq 0 ]; then mv "$f" "$Q/done/$name"; else mv "$f" "$Q/failed/$name"; fi
    stamp "slot $SLOT gpu $gpu: $name exit $rc"
  done
}

on_term() {
  stamp "TERM: returning running tasks to pending"
  for p in $Q/running/.pid.$JOB.*; do [ -f "$p" ] && kill -TERM -- -"$(cat "$p")" 2>/dev/null; done
  sleep 20
  for f in $Q/running/*.$JOB.*; do
    [ -f "$f" ] || continue
    case "$f" in */.pid.*) rm -f "$f"; continue;; esac
    mv "$f" "$Q/pending/$(basename "$f" | sed "s/\.$JOB\.[0-9]*$//")"
  done
  exit 0
}
trap on_term TERM INT

i=0
if [ "${WORKER_TP:-1}" = 2 ] && (( ${#GPUS[@]} >= 2 )); then
  # pair mode: one slot per two GPUs (vLLM tensor parallel 2), e.g. two 16 GB A4000s serve Qwen3-8B in bf16
  for ((k = 0; k + 1 < ${#GPUS[@]}; k += 2)); do
    IFS=', ' read -r _ m1 _ <<< "${GPUS[$k]}"; IFS=', ' read -r _ m2 _ <<< "${GPUS[$((k + 1))]}"
    slot $i "$k,$((k + 1))" "$((m1 + m2))" & i=$((i + 1))
  done
else
  for g in "${GPUS[@]}"; do
    IFS=', ' read -r idx mem _ <<< "$g"
    slot $i "$i" "$mem" & i=$((i + 1))
  done
fi
wait
stamp "worker done"
