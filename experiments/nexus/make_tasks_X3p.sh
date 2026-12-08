#!/bin/bash
# Dec 2 evening, review follow-up: dense retrieval at the 4x budget (8,192 tokens / 50 results) on the poisoned
# LongMemEval_S set, so X1's "Mem0 at 4x budget" row can be compared with dense at the same budget.
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
add() {  # add <name> <gpu_mem_min> <hours> <after...>; body on stdin
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$1 $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0})\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
add 40_x3p_dense_poison 15000 1 "" <<'EOF'
QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")')
$PY_MAIN scripts/vref_retrieve.py --data data/lme_s_poison_late --tag lme_s_poison_late_qwen --emb runs/_emb/qwen3_emb_0.6b \
  --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 --methods vref_dense
$PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_lme_s_poison_late_qwen --data data/lme_s_poison_late
$PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_lme_s_poison_late_qwen --data data/lme_s_poison_late --cap 8192 --max-results 50
EOF
echo "bash $B/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/vref_dense_lme_s_poison_late_qwen runs/vref_dense_lme_s_poison_late_qwen_b8192" \
  | add 41_x3p_eval_dense_poison 22000 2 40_x3p_dense_poison
echo "part X3p queued"
