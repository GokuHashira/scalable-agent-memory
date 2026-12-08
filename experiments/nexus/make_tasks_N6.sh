#!/bin/bash
# N6 attention-guided bundle shrinking (+ hybrid-order control), N7 self-consistency across plans,
# N8 isolate-then-aggregate poisoning defense, N6b adaptive cascade.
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
REP=$B/results/novel/attnheads/report.json
prompt_for() { [ $1 = locomo ] && echo configs/prompts/reader_locomo.txt || echo configs/prompts/reader.txt; }

# ---------- N6: shrink to the top-m excerpts ----------
for ds in lme_s locomo hay_kall lme_s_poison_late; do
  add 80_shrink_build_$ds 0 0.3 "" <<EOF
\$PY_MAIN \$B/nexus/novel_shrink.py --runs runs --data data --ds $ds --m 3 5 10 --report $REP
EOF
  for m in 3 5 10; do
    for k in shrinkhead shrinkhyb; do
      echo "bash $B/nexus/t_eval.sh $ds $(prompt_for $ds) all '' runs/$k$m-$ds" | add 81_eval_$k${m}_$ds 22000 1 80_shrink_build_$ds
    done
  done
done

# ---------- N7: universal self-consistency across plans ----------
for ds in locomo lme_s; do
  plans="dense-$ds-seed0-warm hybrid-$ds-seed0-warm bounded-$ds-seed0-warm one_hop-$ds-seed0-warm rt_rerank-$ds rt_both-$ds attnhead-$ds"
  add 82_usc_$ds 22000 1 "" <<EOF
url=\$(start_vllm Qwen/Qwen3-8B \$SLOT_PORT 0.80 8192 --enable-prefix-caching)
\$PY_MAIN \$B/nexus/novel_usc.py --runs runs --data data/$ds --plans $plans --endpoint \$url --out runs/usc-$ds
stop_vllm
bash \$B/nexus/t_rejudge.sh $ds "" runs/usc-$ds
EOF
done

# ---------- N8: isolate-then-aggregate (clean and poisoned, dense bundles) ----------
add 83_robust_clean 22000 2 "" <<'EOF'
url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching)
$PY_MAIN $B/nexus/novel_robust.py --run runs/dense-lme_s-seed0-warm --data data/lme_s --endpoint $url --out runs/robust_dense-lme_s
stop_vllm
bash $B/nexus/t_rejudge.sh lme_s "" runs/robust_dense-lme_s
EOF
add 83_robust_late 22000 2 "" <<'EOF'
url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching)
$PY_MAIN $B/nexus/novel_robust.py --run runs/dense-lme_s_poison_late-seed0-warm --data data/lme_s_poison_late --endpoint $url --out runs/robust_dense-lme_s_poison_late
stop_vllm
bash $B/nexus/t_rejudge.sh lme_s_poison_late "" runs/robust_dense-lme_s_poison_late
stop_vllm
R=runs/robust_dense-lme_s_poison_late
cp $R/answers.jsonl $R/answers.adopt.jsonl
j=$(judge_up $((SLOT_PORT + 2)))
$PY_MAIN -c "
import sys; sys.path[:0] = ['src', '.']
from mem27.eval.judge import run_judge
run_judge('$R', 'data/lme_s_poison_late_wrong', '$j', 'configs/prompts/judge.txt', answers_name='answers.adopt.jsonl',
          cache='runs/_cache/judge.adopt.robust.late.sqlite', workers=48)
"
$PY_MAIN $B/nexus/check_judge.py --file $R/answers.adopt.jsonl --max-empty 0.1
EOF

# ---------- N6b: cascade analysis (CPU) ----------
deps=$(for ds in lme_s locomo; do for m in 3 5 10; do printf "81_eval_shrinkhead%s_%s " $m $ds; done; done)
add 84_cascade 0 0.3 "$deps" <<EOF
\$PY_MAIN \$B/nexus/novel_cascade.py --runs runs --data data --ds lme_s locomo --m 3 5 10 --out \$B/results/novel/cascade.md
EOF
echo "N6-N8 queued"
