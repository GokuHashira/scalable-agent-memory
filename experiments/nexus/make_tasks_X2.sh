#!/bin/bash
# Dec 2 follow-ups, part 2: the retrieval-side questions left open on the check-in slides.
#   X4  more data at million-token scale: all 500 LongMemEval_M questions (10 shards of 50), the six plans, read-time
#       rerank / expansion, and the AgentIR rule pooled over 400 test questions instead of 77.
#   X5  a no-LLM reranker: bge-reranker-v2-m3 rescoring the same 40 hybrid candidates the LLM reranker reads, on
#       LoCoMo, LongMemEval_S, the 100-question haystack and the 500 LongMemEval_M questions.
#   X7  planted false sentences written by a different model (gpt-oss-20b instead of Qwen3-8B).
#   X8  reader noise across runs: three sampled reader runs (temperature 0.7, seeds 1-3) for dense and rt_both.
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
QPL='QP=$($PY_MAIN -c '"'"'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")'"'"')'
RT=$B/nexus/novel_readtime.py

# ---------- X4 (+ X5 on the same shards) ----------
for k in 0 1 2 3 4 5 6 7 8 9; do
  ds=lmem_s$k
  add 90_lmem_pipe_$ds 15000 3 00_prep_lmem <<EOF
mkdir -p $B/results/lmem
\$PY_MAIN scripts/run_dataset.py --dataset data/$ds --runs-dir runs --out-prefix $B/results/lmem \
  || test -s $B/results/lmem/retrieval_table_$ds.md
EOF
  add 91_lmem_rt_$ds 22000 3 00_prep_lmem <<EOF
$QPL
\$PY_MAIN $RT --data data/$ds --emb runs/_emb/qwen_$ds --query-prefix "\$QP" --embed-only
\$PY_MAIN $RT --data data/$ds --emb runs/_emb/qwen_$ds --query-prefix "\$QP" --variants rt_hybrid rt_xrerank
url=\$(start_vllm Qwen/Qwen3-8B \$SLOT_PORT 0.65 12288 --enable-prefix-caching)
\$PY_MAIN $RT --data data/$ds --endpoint \$url --emb runs/_emb/qwen_$ds --query-prefix "\$QP" --variants rt_rerank rt_both
EOF
  echo "bash $B/nexus/t_eval.sh $ds configs/prompts/reader.txt all '' runs/dense-$ds-seed0-warm runs/bm25-$ds-seed0-warm runs/hybrid-$ds-seed0-warm" \
    | add 92_lmem_eval_$ds 22000 2 90_lmem_pipe_$ds
  echo "bash $B/nexus/t_eval.sh $ds configs/prompts/reader.txt all '' runs/rt_hybrid-$ds runs/rt_xrerank-$ds runs/rt_rerank-$ds runs/rt_both-$ds" \
    | add 93_lmem_evalrt_$ds 22000 2 91_lmem_rt_$ds
done

# ---------- X5 on the datasets already in the deck ----------
for ds in locomo lme_s hay_kall; do
  pr=configs/prompts/reader.txt; [ $ds = locomo ] && pr=configs/prompts/reader_locomo.txt
  add 94_xrerank_$ds 15000 2 "" <<EOF
$QPL
\$PY_MAIN $RT --data data/$ds --emb runs/_emb/qwen_$ds --query-prefix "\$QP" --variants rt_xrerank
EOF
  echo "bash $B/nexus/t_eval.sh $ds $pr all '' runs/rt_xrerank-$ds" | add 95_eval_xrerank_$ds 22000 2 94_xrerank_$ds
done

# ---------- X7 ----------
add 96_poisonoss_build 22000 2 "" <<EOF
url=\$(judge_up \$SLOT_PORT)
mkdir -p $B/data/oss
\$PY_MAIN $B/nexus/novel_poison.py --data data/lme_s --endpoint \$url --out-root $B/data/oss --variants late \
  --writer gpt-oss --cache runs/_cache/poison_oss.sqlite
ln -sfn $B/data/oss/lme_s_poison_late \$REPO/data/lme_s_poisonoss_late
ln -sfn $B/data/oss/lme_s_poison_late_wrong \$REPO/data/lme_s_poisonoss_late_wrong
test -s data/lme_s_poisonoss_late/planted.json
EOF
add 97_poisonoss_pipe 15000 3 96_poisonoss_build <<EOF
\$PY_MAIN scripts/run_dataset.py --dataset data/lme_s_poisonoss_late --runs-dir runs --out-prefix $B/results/novel \
  || test -s $B/results/novel/retrieval_table_lme_s_poisonoss_late.md
EOF
for p in dense bm25 hybrid bounded; do
  echo "bash $B/nexus/t_xeval.sh lme_s_poisonoss_late configs/prompts/reader.txt lme_s_poisonoss_late_wrong runs/$p-lme_s_poisonoss_late-seed0-warm" \
    | add 98_poisonoss_eval_$p 22000 2 97_poisonoss_pipe
done

# ---------- X8 ----------
for s in 1 2 3; do
  echo "MEM27_READER_TEMP=0.7 MEM27_READER_SEED=$s bash $B/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all s$s runs/dense-locomo-seed0-warm runs/rt_both-locomo" \
    | add 99_seed${s}_locomo 22000 2 ""
  echo "MEM27_READER_TEMP=0.7 MEM27_READER_SEED=$s bash $B/nexus/t_eval.sh lme_s configs/prompts/reader.txt all s$s runs/dense-lme_s-seed0-warm runs/rt_both-lme_s" \
    | add 99_seed${s}_lme_s 22000 2 ""
done
echo "part X2 queued"
