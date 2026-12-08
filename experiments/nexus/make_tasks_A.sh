#!/bin/bash
# Stage A of V's plan: data (V3), reader-free pipelines (V4 + inputs for V6/V7), memory systems on the
# LongMemEval_M subset (V8), and reader + judge passes. Writes task files into $B/queue/pending.
# Re-running only adds tasks that are not already pending / running / done.
set -euo pipefail
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
Q=$B/queue; mkdir -p $Q/{pending,running,done,failed}
LME_M_IDS=$B/results/lme_m_20_ids.txt

add() {  # add <name> <gpu_mem_min> <hours> <after> <<body
  local name=$1.task
  if ls $Q/pending/$name $Q/done/$name $Q/running/$name.* >/dev/null 2>&1; then cat >/dev/null; return; fi
  { echo "#!/bin/bash"; echo "# GPU_MEM_MIN=$2"; echo "# HOURS=$3"; echo "# AFTER=$4"
    echo "source $B/nexus/env_nexus.sh; source $B/nexus/lib.sh"
    echo "stamp \"task $1 start on \$(nvidia-smi --query-gpu=name --format=csv,noheader -i \${CUDA_VISIBLE_DEVICES:-0})\""
    cat; echo "stamp \"task $1 OK\""; echo "touch $Q/done/$1"; } > $Q/pending/$name
  echo "added $name"
}

# ---------- V3: conversions, 20-question LongMemEval_M subset, one dataset per history ----------
add 00_prep_data 0 2 env_ready <<'EOF'
mkdir -p $B/data $B/runs $B/results
for d in lme_m lme_s locomo lme_m_20 lme_m_20_h; do ln -sfn $B/data/$d $REPO/data/$d; done
[ -L $REPO/runs ] || { rm -rf $REPO/runs; ln -sfn $B/runs $REPO/runs; }
R=$B/data/raw
[ -s $B/data/lme_s/questions.jsonl ] || $PY_MAIN -m mem27.data.longmemeval --src $R/longmemeval/longmemeval_s_cleaned.json --out $B/data/lme_s
[ -s $B/data/locomo/questions.jsonl ] || $PY_MAIN -m mem27.data.locomo --src $R/locomo/locomo10.json --out $B/data/locomo
[ -s $B/data/lme_m/questions.jsonl ] || $PY_MAIN -m mem27.data.longmemeval --src $R/longmemeval/longmemeval_m_cleaned.json --out $B/data/lme_m
[ -s $B/data/lme_m_20/questions.jsonl ] || $PY_MAIN scripts/make_subset.py --dataset $B/data/lme_m --split test --n 20 --seed 0 --out $B/data/lme_m_20
cp $B/data/lme_m_20/subset_ids.txt $B/results/lme_m_20_ids.txt
cp $B/data/lme_m_20/subset.json $B/results/lme_m_20_subset.json
$PY_MAIN - <<'PY'
import json, os
from pathlib import Path
B = os.environ["B"]; src = Path(B, "data/lme_m_20"); out = Path(B, "data/lme_m_20_h")
qs = [json.loads(l) for l in (src / "questions.jsonl").read_text().splitlines() if l.strip()]
by_h = {}
for q in qs: by_h.setdefault(q["history_id"], []).append(q)
notes = {}
with (src / "notes.jsonl").open() as f:
    for line in f: notes.setdefault(json.loads(line)["history_id"], []).append(line)
for h, hq in by_h.items():
    d = out / h; d.mkdir(parents=True, exist_ok=True)
    (d / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in hq))
    (d / "notes.jsonl").write_text("".join(notes[h]))
    print(h, len(hq), "questions", len(notes[h]), "notes")
(out / "histories.txt").write_text("\n".join(sorted(by_h)) + "\n")
PY
EOF

# ---------- V4 (+ inputs for V6 / V7): six plans, reader-free tables ----------
for ds in lme_m_20 lme_s locomo; do
  hrs=2; [ $ds = locomo ] && hrs=1
  add 10_pipeline_$ds 15000 $hrs 00_prep_data <<EOF
$PY_MAIN scripts/run_dataset.py --dataset data/$ds --runs-dir runs --out-prefix $B/results \
  || { echo "pipeline exited non-zero (cascades need a dev split; the recall table is written before them)";
       test -s $B/results/retrieval_table_$ds.md; }
EOF
done

echo "stage A base tasks queued"
