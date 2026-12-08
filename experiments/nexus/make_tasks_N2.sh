#!/bin/bash
# Additions for paper-level rigor:
#   N3 poisoning on all six plans; a reader-side defense (reader_skeptic.txt) on poisoned AND clean runs, so the
#      defense's cost on clean data is measured with the same paired questions.
#   N2 read-time LLM at full LongMemEval_M scale (100 questions, ~475 sessions per history).
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
cp $B/nexus/reader_skeptic.txt $REPO/configs/prompts/reader_skeptic.txt
add() {
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0} | paste -sd+)\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
SK=configs/prompts/reader_skeptic.txt
for w in late early; do
  for p in bounded one_hop summary_first; do
    echo "bash $B/nexus/t_poison.sh $w $p '' configs/prompts/reader.txt" | add 59_poison_eval_${w}_$p 22000 2 58_poison_pipeline_$w
  done
  for p in bm25 dense hybrid bounded; do
    echo "bash $B/nexus/t_poison.sh $w $p skeptic $SK" | add 59s_poison_def_${w}_$p 22000 2 58_poison_pipeline_$w
  done
done
for p in bm25 dense hybrid bounded; do
  echo "bash $B/nexus/t_eval.sh lme_s $SK all skeptic runs/$p-lme_s-seed0-warm" | add 21s_eval_lme_s_skeptic_$p 22000 2 10_pipeline_lme_s
done

# N2 at full LongMemEval_M scale
add 55_readtime_hay_kall 22000 3 51_hay_pipeline_kall <<'EOF'
url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching)
QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")')
$PY_MAIN $B/nexus/novel_readtime.py --data data/hay_kall --endpoint $url --emb runs/_emb/qwen_hay_kall --query-prefix "$QP"
EOF
for v in rt_hybrid rt_expand rt_rerank rt_both; do
  echo "bash $B/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/$v-hay_kall" | add 56_eval_${v}_hay_kall 22000 2 55_readtime_hay_kall
done
echo "N2 additions queued"
