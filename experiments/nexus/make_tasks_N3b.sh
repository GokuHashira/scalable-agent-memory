#!/bin/bash
# N3b: poisoning dose (the same false sentence in 3 recent sessions) and source (stated by the assistant).
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
add() {
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0} | paste -sd+)\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
add 57b_poison_build2 22000 1 "" <<'EOF'
url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 8192 --enable-prefix-caching)
$PY_MAIN $B/nexus/novel_poison.py --data data/lme_s --endpoint $url --out-root $B/data --variants late_x3 late_asst
for d in $B/data/lme_s_poison_late_x3* $B/data/lme_s_poison_late_asst*; do ln -sfn $d $REPO/data/$(basename $d); done
EOF
for w in late_x3 late_asst; do
  add 58b_poison_pipeline_$w 15000 2 57b_poison_build2 <<EOF
\$PY_MAIN scripts/run_dataset.py --dataset data/lme_s_poison_$w --runs-dir runs --out-prefix \$B/results/novel \\
  || test -s \$B/results/novel/retrieval_table_lme_s_poison_$w.md
EOF
  for p in dense hybrid bm25; do
    echo "bash $B/nexus/t_poison.sh $w $p '' configs/prompts/reader.txt" | add 59b_poison_eval_${w}_$p 22000 2 58b_poison_pipeline_$w
  done
done
echo "N3b queued"
