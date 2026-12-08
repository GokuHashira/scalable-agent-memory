#!/bin/bash
# Mem0 / A-Mem on subset histories 11-20 in packs of 5 histories per task: one vLLM writer serves the 5 histories
# concurrently (batched), which needs a >= 40 GB GPU (A6000 / L40S / H200). Replaces the one-history 43_ / 44_
# tasks that have not started.
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue
H=$B/data/lme_m_20_h
P=$B/data/lme_m_20_packs
mkdir -p $P
ln -sfn $P $REPO/data/lme_m_20_packs
mapfile -t ALL < $H/histories.txt
for k in 1 2; do
  name=pack$k; d=$P/$name; mkdir -p $d
  : > $d/notes.jsonl; : > $d/questions.jsonl; : > $d/histories.txt
  for h in "${ALL[@]:$((5 + 5 * k)):5}"; do
    cat $H/$h/notes.jsonl >> $d/notes.jsonl; cat $H/$h/questions.jsonl >> $d/questions.jsonl; echo $h >> $d/histories.txt
    rm -f $Q/pending/43_mem0_$h.task $Q/pending/44_amem_$h.task
  done
  for sys in mem0 amem; do
    n=43; [ $sys = amem ] && n=44
    t=${n}_${sys}_$name
    [ -e $Q/pending/$t.task ] || [ -e $Q/done/$t.task ] || {
      printf '%s\n' "#!/bin/bash" "# GPU_MEM_MIN=44000" "# HOURS=12" "# AFTER=00_prep_data" "# NO_PREEMPT=1" \
        "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh" \
        "stamp \"task $t start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0})\"" \
        "bash $B/nexus/t_memsys.sh $sys pack $name" "stamp \"task $t OK\"" "touch $Q/done/$t" > $Q/pending/$t.task
      echo "added $t ($(paste -sd, $d/histories.txt))"
    }
  done
done
ls $Q/pending | grep -E "^4[34]_"
