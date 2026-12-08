#!/bin/bash
# Submit pull-workers on every account / partition / QoS V can use on Nexus. All of them drain the same queue.
#   bash submit.sh            # the default fleet
#   bash submit.sh scav 4     # only N extra scavenger workers
# Per-QoS caps (sacctmgr, Dec 1): vulcan-high 2 jobs x (4 GPU, 16 CPU, 128G, 36 h); vulcan-medium 2 x (2 GPU, 8 CPU,
# 64G, 3 d); vulcan-default 2 x (1 GPU, 4 CPU, 32G); *-h200 variants on the H200 node (high 4 GPU / 64 CPU / 1T);
# vulcan-ampere allows at most 4 CPU and 48G per non-H200 GPU. tron (account nexus): 4 GPUs per user in all.
# vulcan-scavenger / scavenger are pre-emptible: the worker puts interrupted tasks back in the queue.
set -euo pipefail
ACCT=${SLURM_ACCOUNT:?set SLURM_ACCOUNT (see site.env.example)}
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
W=$B/nexus/worker.sbatch
mkdir -p $B/logs/workers
sub() {  # sub <account> <partition> <qos> <gres> <cpus> <mem> <time> [count]
  local n=${8:-1} i
  for ((i = 0; i < n; i++)); do
    if id=$(sbatch --parsable -A "$1" -p "$2" -q "$3" --gres="$4" -c "$5" --mem "$6" -t "$7" -J "m27v_${3}" -o "$B/logs/workers/%x-%j.out" $W 2>&1); then
      echo "submitted $id  $1/$2/$3 $4"
    else
      echo "FAILED   $1/$2/$3 $4: $id"
    fi
  done
}
case "${1:-all}" in
  all)
    # shapes that start at once (sbatch --test-only, Dec 1 16:15); each vulcan QoS allows 2 jobs per user
    sub "$ACCT" "$ACCT" vulcan-high    gpu:rtxa6000:2 8  64G  1-12:00:00 1
    sub "$ACCT" vulcan-ampere  vulcan-high    gpu:rtxa5000:4 16 128G 1-12:00:00 1
    sub "$ACCT" vulcan-ampere  vulcan-medium  gpu:rtxa6000:1 4  32G  2-00:00:00 1
    sub "$ACCT" vulcan-ampere  vulcan-medium  gpu:rtxa5000:2 8  64G  2-00:00:00 1
    sub "$ACCT" vulcan-ampere  vulcan-default gpu:rtxa6000:1 4  32G  3-00:00:00 1
    sub "$ACCT" vulcan-ampere  vulcan-default gpu:rtxa5000:1 4  32G  3-00:00:00 1
    # the H200 node (queued; starts when an H200 frees up)
    sub "$ACCT" vulcan-ampere vulcan-high-h200   gpu:h200-sxm:1 8 128G 1-12:00:00 1
    sub "$ACCT" vulcan-ampere vulcan-medium-h200 gpu:h200-sxm:1 8 128G 2-00:00:00 1
    # tron (account nexus): 4 GPUs per user in total
    sub nexus tron high gpu:rtxa5000:4 16 128G 1-00:00:00 1
    # pre-emptible capacity
    sub "$ACCT" vulcan-scavenger vulcan-scavenger gpu:rtxa5000:2 8 64G 1-00:00:00 3
    sub scavenger scavenger scavenger gpu:rtxa6000:2 8 64G 1-00:00:00 1
    sub scavenger scavenger scavenger gpu:l40s:2 8 64G 1-00:00:00 1
    ;;
  scav) sub scavenger scavenger scavenger gpu:rtxa6000:1 4 32G 1-00:00:00 "${2:-2}" ;;
  more)  # every other GPU type with free cards (pre-emptible): A4000 16 GB takes reader-free tasks only
    sub scavenger scavenger scavenger gpu:rtxa4000:2 8 64G 1-00:00:00 4
    sub "$ACCT" vulcan-scavenger vulcan-scavenger gpu:rtxa4000:2 8 64G 1-00:00:00 2
    sub scavenger scavenger scavenger gpu:rtx3090:2 8 64G 1-00:00:00 1
    sub scavenger scavenger scavenger gpu:rtx6000ada:2 8 64G 1-00:00:00 1
    sub scavenger scavenger scavenger gpu:rtxa5000:2 8 64G 1-00:00:00 2
    sub scavenger scavenger scavenger gpu:l40s:1 4 32G 1-00:00:00 2
    sub "$ACCT" vulcan-scavenger vulcan-scavenger gpu:rtxa6000:1 4 32G 1-00:00:00 2 ;;
  small)  # 24 GB GPUs for pipelines / embedding (A5000 on tron and vulcan-scavenger)
    sub "$ACCT" vulcan-scavenger vulcan-scavenger gpu:rtxa5000:1 4 32G 12:00:00 "${2:-2}" ;;
esac
squeue -u $USER -o "%.10i %.12P %.18j %.2t %.10M %.12b %R" | sort -k3
