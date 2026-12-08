#!/bin/bash
# N4: memory-retrieval heads. 05_test_attn (5-question smoke test) -> 63_attn_<ds> extraction -> 64 analysis ->
# 65 reader + judge on the head-reranked bundles. Names sort before the long 70_/71_ memory-system tasks.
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
rm -f $Q/pending/05_test_attn.task

add 05_test_attn 22000 0.5 "" <<'EOF'
$PY_MAIN $B/nexus/novel_attnheads.py --data data/lme_s --emb runs/_emb/qwen_lme_s --out runs/attn_test --k 30 --limit 5 --query-prefix "$QP"
$PY_MAIN - <<'PY'
import numpy as np
z = np.load("runs/attn_test/scores.npz")
s = z["scores"].astype(float)
print("scores", s.shape, "gold per q", z["gold"].sum(1), "seq_len", z["seq_len"])
print("mean attention mass on excerpts per head:", round(s.sum(-1).mean(), 3))
PY
EOF

emb_for() { case $1 in lme_s_poison_*) echo runs/_emb/qwen_$1;; *) echo runs/_emb/qwen_$1;; esac; }
for ds in lme_s locomo lme_m_20 hay_kall lme_s_poison_late lme_s_poison_early; do
  hrs=1; [ $ds = locomo ] && hrs=2
  pre=""
  case $ds in lme_s_poison_*) pre="[ -d runs/_emb/qwen_$ds ] || cp -r runs/_emb/qwen_lme_s runs/_emb/qwen_$ds";; esac
  add 63_attn_$ds 22000 $hrs 05_test_attn <<EOF
$pre
\$PY_MAIN \$B/nexus/novel_attnheads.py --data data/$ds --emb $(emb_for $ds) --out runs/attn_$ds --k 30 --query-prefix "\$QP"
EOF
done

deps="63_attn_lme_s 63_attn_locomo 63_attn_lme_m_20 63_attn_hay_kall 63_attn_lme_s_poison_late 63_attn_lme_s_poison_early"
add 64_attn_analyze 0 0.5 "$deps" <<'EOF'
mkdir -p $B/results/novel/attnheads
$PY_MAIN $B/nexus/novel_attnheads_analyze.py --runs runs --data data --select lme_s \
  --targets lme_s locomo lme_m_20 hay_kall lme_s_poison_late lme_s_poison_early --out $B/results/novel/attnheads
EOF
for ds in lme_s locomo lme_m_20 hay_kall; do
  prompt=configs/prompts/reader.txt; [ $ds = locomo ] && prompt=configs/prompts/reader_locomo.txt
  echo "bash $B/nexus/t_eval.sh $ds $prompt all '' runs/attnhead-$ds" | add 65_eval_attnhead_$ds 22000 2 64_attn_analyze
done
echo "N4 queued"
