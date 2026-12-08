#!/bin/bash
# Dec 2 follow-ups, part 1: the memory-system questions left open on the check-in slides.
#   X1  does LLM-maintained memory resist one planted false sentence? Mem0, A-Mem, All-Mem (Qwen3-8B writer) on
#       the 97 histories of G's LongMemEval_S 100-question subset that have a planted sentence, clean and poisoned.
#   X2  a stronger writer: the same three systems on all 10 LoCoMo conversations with gpt-oss-120b as writer, plus
#       a Qwen3-8B rebuild on this cluster (so writer size is the only difference).
#   X3  is the shared budget fair to memory systems? Every X1/X2 build is scored at the frozen budget (2,048
#       tokens / 20 results) and at 4x (8,192 / 50), against dense retrieval at both budgets.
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
declare -A HRS_Q8=([allmem]=1 [mem0]=3 [amem]=6)
declare -A HRS_120=([allmem]=2 [mem0]=4 [amem]=8)

# ---------- X1 ----------
for sys in allmem mem0 amem; do
  for v in clean poison; do
    deps=""
    for p in $(cat $REPO/data/x1_${v}_packs/packs.txt); do
      echo "bash $B/nexus/t_memsys2.sh $sys q8b data/x1_${v}_packs/$p runs/x1_${sys}_${v}/h/$p" \
        | add 80_x1_${sys}_${v}_$p 22000 ${HRS_Q8[$sys]} ""
      deps="$deps 80_x1_${sys}_${v}_$p"
    done
    case $sys in amem) extra="_direct";; allmem) extra="_k20";; *) extra="";; esac
    runs="runs/x1_${sys}_${v} runs/x1_${sys}_${v}_big"
    [ -n "$extra" ] && runs="$runs runs/x1_${sys}_${v}$extra runs/x1_${sys}_${v}${extra}_big"
    if [ $v = clean ]; then ev="lme_s configs/prompts/reader.txt -"
    else ev="lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong"; fi
    add 86_x1eval_${sys}_${v} 22000 3 "$deps" <<EOF
\$PY_MAIN $B/nexus/x_merge.py --run runs/x1_${sys}_${v} --packs data/x1_${v}_packs/packs.txt --system $sys
bash $B/nexus/t_xeval.sh $ev $runs
EOF
  done
done

# ---------- X2 ----------
for w in q8b oss120b; do
  for sys in allmem mem0 amem; do
    deps=""
    for h in $(cat $REPO/data/x2_locomo_h/histories.txt); do
      if [ $w = q8b ]; then echo "bash $B/nexus/t_memsys2.sh $sys q8b data/x2_locomo_h/$h runs/x2_${sys}_q8b/h/$h" \
          | add 81_x2_${sys}_q8b_$h 22000 ${HRS_Q8[$sys]} ""
      else echo "bash $B/nexus/t_memsys2.sh $sys oss120b data/x2_locomo_h/$h runs/x2_${sys}_oss120b/h/$h" \
          | add 79_x2_${sys}_oss120b_$h 75000 ${HRS_120[$sys]} "00_fetch2"; fi
      deps="$deps $([ $w = q8b ] && echo 81 || echo 79)_x2_${sys}_${w}_$h"
    done
    case $sys in amem) extra="_direct";; allmem) extra="_k20";; *) extra="";; esac
    runs="runs/x2_${sys}_${w} runs/x2_${sys}_${w}_big"
    [ -n "$extra" ] && runs="$runs runs/x2_${sys}_${w}$extra runs/x2_${sys}_${w}${extra}_big"
    add 87_x2eval_${sys}_${w} 22000 3 "$deps" <<EOF
\$PY_MAIN $B/nexus/x_merge.py --run runs/x2_${sys}_${w} --packs data/x2_locomo_h/histories.txt --system $sys
bash $B/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - $runs
EOF
  done
done

# ---------- X3: dense at both budgets (reference retriever, same embedder) ----------
add 83_x3_dense_locomo 15000 1 "" <<'EOF'
QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")')
$PY_MAIN scripts/vref_retrieve.py --data data/locomo --tag locomo_qwen --emb runs/_emb/qwen3_emb_0.6b \
  --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 --methods vref_dense
$PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_locomo_qwen --data data/locomo
$PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_locomo_qwen --data data/locomo --cap 8192 --max-results 50
EOF
add 83_x3_dense_lme_s 15000 1 "" <<'EOF'
$PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_lme_s_qwen --data data/lme_s --cap 8192 --max-results 50
EOF
echo "bash $B/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/vref_dense_locomo_qwen runs/vref_dense_locomo_qwen_b8192" \
  | add 88_x3eval_dense_locomo 22000 2 83_x3_dense_locomo
echo "bash $B/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_dense_lme_s_qwen_b8192" \
  | add 88_x3eval_dense_lme_s 22000 2 83_x3_dense_lme_s
echo "part X queued"
