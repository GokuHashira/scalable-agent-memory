#!/bin/bash
# N2b: read-time compute frontier (LLM rerank depth 10 / 20 / 80; 40 is the existing rt_rerank) on LoCoMo + LME_S.
# N5:  delete the assistant half of the memory (LongMemEval_S user-only), six plans + reader/judge on three.
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
add() {
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0} | paste -sd+)\""
    echo "QP=\$(\$PY_MAIN -c 'import yaml; print(yaml.safe_load(open(\"configs/retrieval.yaml\"))[\"encoder\"][\"query_prefix\"], end=\"\")')"
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
for ds in locomo lme_s; do
  prompt=configs/prompts/reader.txt; [ $ds = locomo ] && prompt=configs/prompts/reader_locomo.txt
  for d in 10 20 80; do
    add 66_rtdepth_${ds}_d$d 22000 2 "" <<EOF
mem=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i \${CUDA_VISIBLE_DEVICES:-0} | sed -n 1p)
if (( mem >= 40000 )); then util=0.70; elif [[ "\${CUDA_VISIBLE_DEVICES:-0}" == *,* ]]; then util=0.65; else util=0.80; fi
\$PY_MAIN \$B/nexus/novel_readtime.py --data data/$ds --emb runs/_emb/qwen_$ds --query-prefix "\$QP" --embed-only
url=\$(start_vllm Qwen/Qwen3-8B \$SLOT_PORT \$util 12288 --enable-prefix-caching)
\$PY_MAIN \$B/nexus/novel_readtime.py --data data/$ds --endpoint \$url --emb runs/_emb/qwen_$ds --query-prefix "\$QP" \\
  --variants rt_rerank --rerank-depth $d --suffix _d$d
EOF
    echo "bash $B/nexus/t_eval.sh $ds $prompt all '' runs/rt_rerank_d$d-$ds" | add 67_eval_rt_rerank_d${d}_$ds 22000 2 66_rtdepth_${ds}_d$d
  done
done

add 68_prune_build 0 0.5 "" <<'EOF'
$PY_MAIN $B/nexus/novel_prune.py --data data/lme_s --out $B/data/lme_s_useronly
ln -sfn $B/data/lme_s_useronly $REPO/data/lme_s_useronly
cp $B/data/lme_s_useronly/prune.json $B/results/novel/prune_lme_s_useronly.json
EOF
add 68_prune_pipeline 15000 2 68_prune_build <<'EOF'
$PY_MAIN scripts/run_dataset.py --dataset data/lme_s_useronly --runs-dir runs --out-prefix $B/results/novel \
  || test -s $B/results/novel/retrieval_table_lme_s_useronly.md
EOF
for p in dense hybrid bm25 bounded; do
  echo "bash $B/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/$p-lme_s_useronly-seed0-warm" \
    | add 69_eval_prune_$p 22000 2 68_prune_pipeline
done
echo "N2b + N5 queued"
