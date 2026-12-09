#!/bin/bash
# Stage B (needs 00_prep_data done): task 8 memory systems per LongMemEval_M history, reader + judge passes for the
# six plans on LongMemEval_M-20 / LongMemEval_S / LoCoMo (task 4, inputs to tasks 6 / 7), and the harness-validation
# reference retrievers (task 2).
# Task bodies call t_memsys.sh / t_eval.sh, which pick server settings from the GPU they land on (A5000 24 GB
# up to H200 141 GB).
set -euo pipefail
source $NEXUS_ROOT/nexus/env_nexus.sh
Q=$B/queue
add() {
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    case $1 in 4[1-4]_*) echo "# NO_PREEMPT=1";; esac
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0})\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}
HIST=$B/data/lme_m_20_h/histories.txt
[ -s $HIST ] || { echo "run 00_prep_data first"; exit 1; }

# ---------- task 8: memory systems, one history per task ----------
# Deadline order: All-Mem (cheap) on all 20; Mem0 and A-Mem on the first 10 histories (the plan's 10-question
# fallback), then the other 10 as capacity allows. Task names sort in that order.
i=0
for h in $(cat $HIST); do
  echo "bash $B/nexus/t_memsys.sh allmem $h" | add 40_allmem_$h 22000 4 00_prep_data
  if (( i < 10 )); then a=41; b=42; else a=43; b=44; fi
  echo "bash $B/nexus/t_memsys.sh mem0 $h" | add ${a}_mem0_$h 22000 14 00_prep_data
  echo "bash $B/nexus/t_memsys.sh amem $h" | add ${b}_amem_$h 22000 12 00_prep_data
  i=$((i + 1))
done

# ---------- six plans: reader + judge ----------
for p in bm25 dense hybrid summary_first one_hop bounded; do
  echo "bash $B/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/$p-lme_m_20-seed0-warm" \
    | add 20_eval_lme_m_20_$p 22000 1 10_pipeline_lme_m_20
  echo "bash $B/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/$p-lme_s-seed0-warm" \
    | add 21_eval_lme_s_$p 22000 3 10_pipeline_lme_s
  echo "bash $B/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/$p-locomo-seed0-warm" \
    | add 22_eval_locomo_$p 22000 3 10_pipeline_locomo
done

# ---------- task 2: the harness-validation reference retrievers (vref) rerun on the frozen Qwen embedder (findings 3.2, 3.4, 3.5) ----------
add 30_vref_lme_s 15000 2 00_prep_data <<'EOF'
QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")')
$PY_MAIN scripts/harness_ref_retrieve.py --data data/lme_s --tag lme_s_qwen --emb runs/_emb/qwen3_emb_0.6b \
  --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048
$PY_MAIN scripts/pack_rankings.py --run runs/vref_bm25_lme_s_qwen runs/vref_dense_lme_s_qwen runs/vref_hybrid_lme_s_qwen --data data/lme_s
$PY_MAIN scripts/pack_rankings.py --run runs/vref_hybrid_lme_s_qwen --data data/lme_s --cap 256 512 1024 4096 8192
EOF
for r in vref_bm25_lme_s_qwen vref_dense_lme_s_qwen vref_hybrid_lme_s_qwen \
         vref_hybrid_lme_s_qwen_b256 vref_hybrid_lme_s_qwen_b512 vref_hybrid_lme_s_qwen_b1024 \
         vref_hybrid_lme_s_qwen_b4096 vref_hybrid_lme_s_qwen_b8192; do
  echo "bash $B/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/$r" | add 31_eval_$r 22000 2 30_vref_lme_s
done
echo "stage B queued"
