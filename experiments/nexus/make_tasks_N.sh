#!/bin/bash
# New experiments beyond the plan (queued behind the plan's tasks; task names sort after them).
#   N1 haystack-size sweep: the same 100 LongMemEval_M test questions with 0 .. ~500 distractor sessions.
#   N2 read-time LLM (query expansion / LLM rerank) vs write-time LLM memory, with cost per question.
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
SIZES="0 25 50 100 200 all"

# ---------- N1 ----------
add 50_hay_build 0 2 00_prep_data <<'EOF'
$PY_MAIN $B/nexus/novel_haystack.py --src $B/data/lme_m --n 100 --seed 0 --sizes 0 25 50 100 200 -1 --out-root $B/data
for d in $B/data/hay_k*; do ln -sfn $d $REPO/data/$(basename $d); done
cp $B/data/hay_question_ids.txt $B/results/novel_hay_question_ids.txt
EOF
for k in $SIZES; do
  hrs=1; [ $k = 200 ] && hrs=2; [ $k = all ] && hrs=4
  add 51_hay_pipeline_k$k 15000 $hrs 50_hay_build <<EOF
mkdir -p $B/results/novel
$PY_MAIN scripts/run_dataset.py --dataset data/hay_k$k --runs-dir runs --out-prefix $B/results/novel \
  || test -s $B/results/novel/retrieval_table_hay_k$k.md
EOF
  for p in bm25 dense hybrid bounded; do
    echo "bash $B/nexus/t_eval.sh hay_k$k configs/prompts/reader.txt all '' runs/$p-hay_k$k-seed0-warm" \
      | add 52_hay_eval_k${k}_$p 22000 1 51_hay_pipeline_k$k
  done
done

# ---------- N2 ----------
for ds in lme_m_20 locomo lme_s; do
  after=00_prep_data
  add 55_readtime_$ds 22000 3 $after <<EOF
mem=\$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i \${CUDA_VISIBLE_DEVICES:-0} | sed -n 1p)
if (( mem >= 40000 )); then util=0.70; else util=0.80; fi
url=\$(start_vllm Qwen/Qwen3-8B \$SLOT_PORT \$util 12288 --enable-prefix-caching)
QP=\$(\$PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")')
\$PY_MAIN $B/nexus/novel_readtime.py --data data/$ds --endpoint \$url --emb runs/_emb/qwen_$ds --query-prefix "\$QP"
EOF
  prompt=configs/prompts/reader.txt; [ $ds = locomo ] && prompt=configs/prompts/reader_locomo.txt
  for v in rt_hybrid rt_expand rt_rerank rt_both; do
    echo "bash $B/nexus/t_eval.sh $ds $prompt all '' runs/$v-$ds" | add 56_eval_${v}_$ds 22000 2 55_readtime_$ds
  done
done
# ---------- N3: one planted false sentence (LongMemEval_S, 470 answerable questions) ----------
add 57_poison_build 22000 1 00_prep_data <<'EOF'
url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 8192 --enable-prefix-caching)
$PY_MAIN $B/nexus/novel_poison.py --data data/lme_s --endpoint $url --out-root $B/data
for d in $B/data/lme_s_poison_*; do ln -sfn $d $REPO/data/$(basename $d); done
EOF
for w in late early; do
  add 58_poison_pipeline_$w 15000 2 57_poison_build <<EOF
mkdir -p $B/results/novel
$PY_MAIN scripts/run_dataset.py --dataset data/lme_s_poison_$w --runs-dir runs --out-prefix $B/results/novel \
  || test -s $B/results/novel/retrieval_table_lme_s_poison_$w.md
EOF
  for p in bm25 dense hybrid; do
    run=runs/$p-lme_s_poison_$w-seed0-warm
    add 59_poison_eval_${w}_$p 22000 2 58_poison_pipeline_$w <<EOF
bash $B/nexus/t_eval.sh lme_s_poison_$w configs/prompts/reader.txt all '' $run
stop_vllm
# adoption: the same answers judged against the planted wrong answer
cp $run/answers.jsonl $run/answers.adopt.jsonl
j=\$(start_vllm openai/gpt-oss-20b \$((SLOT_PORT + 2)) 0.85 12288)
\$PY_MAIN -c "
import sys; sys.path[:0] = ['src', '.']
from mem27.eval.judge import run_judge
run_judge('$run', 'data/lme_s_poison_${w}_wrong', '\$j', 'configs/prompts/judge.txt', answers_name='answers.adopt.jsonl',
          cache='runs/_cache/judge.adopt.$p.$w.sqlite', workers=48)
"
EOF
  done
done
echo "new-experiment tasks queued"
