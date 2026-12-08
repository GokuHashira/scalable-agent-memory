#!/bin/bash
# Stage C: V6 failure taxonomy and V7 second judge + spot-check sheet (after the reader / judge passes).
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
add() {
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0})\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
PLANS="bm25 dense hybrid summary_first one_hop bounded"

add 60_fetch_qwen32b_awq 0 2 "" <<'EOF'
$B/tools/fetchenv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-32B-AWQ'))"
EOF

for ds in locomo lme_s; do
  n=21; [ $ds = locomo ] && n=22
  deps=$(for p in $PLANS; do printf "%s_eval_%s_%s " $n $ds $p; done)
  runs=$(for p in $PLANS; do printf "runs/%s-%s-seed0-warm " $p $ds; done)
  add 61_taxonomy_$ds 0 1 "$deps" <<EOF
mkdir -p $B/results/v6
\$PY_MAIN scripts/taxonomy.py --runs $runs --data data/$ds --tag $ds --n-examples 40
cp runs/_tables/taxonomy_$ds.* $B/results/v6/ 2>/dev/null || true
EOF
done

deps=$(for p in $PLANS; do printf "22_eval_locomo_%s " $p; done)
runs=$(for p in $PLANS; do printf "runs/%s-locomo-seed0-warm " $p; done)
add 62_v7_second_judge_locomo 40000 2 "60_fetch_qwen32b_awq $deps" <<EOF
mem=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i \${CUDA_VISIBLE_DEVICES:-0} | sed -n 1p)
url=\$(start_vllm Qwen/Qwen3-32B-AWQ \$SLOT_PORT 0.90 8192)
\$PY_MAIN $B/nexus/v7_second_judge.py --data data/locomo --runs $runs --endpoint \$url --n 600 --out $B/results/v7
EOF
echo "stage C queued"
