#!/usr/bin/env bash
# Slice K — §5 REAL integration: G's real plans + V's real data/labels, scored by K's oracle.
#
# This runs the OTHER slices' actual code (G = gkdev, V = vgdev in the shared repo
# GokuHashira/scalable-agent-memory), so it executes external code and is gated behind the
# sandbox by default — run it only after the user authorizes it (permission rule / `!`).
# It writes nothing into K's committed tree beyond runs/analysis outputs; G/V live in _external/.
#
# Usage:
#   bash run_real_integration.sh fixture     # CPU-only smoke: G's real BM25 on the shared fixture
#   bash run_real_integration.sh full        # full six-plan real run on V's data (NEEDS GPUs)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
MODE="${1:-fixture}"
KPY="$ROOT/.venv/bin/python"            # K's venv (has the oracle)
REPO="git@github.com:GokuHashira/scalable-agent-memory.git"

# ---- 0. worktrees of the real slices -------------------------------------------------
[ -d _external/gkdev ] || git worktree add _external/gkdev origin/gkdev
[ -d _external/vgdev ] || git worktree add _external/vgdev origin/vgdev

# ---- 1. G's venv (retrieval) + V's venv (data/judge) ---------------------------------
mk_venv () {  # $1 = dir
  if [ ! -d "$1/.venv_x" ]; then
    uv venv "$1/.venv_x" -p 3.11 -q
    uv pip install -q --python "$1/.venv_x/bin/python" -e "$1"
  fi
}
mk_venv _external/gkdev
GPY="$ROOT/_external/gkdev/.venv_x/bin/python"

if [ "$MODE" = "fixture" ]; then
  # ---- CPU smoke: G's REAL bm25 on the shared fixture, scored by K's oracle ----------
  ( cd _external/gkdev
    PYTHONPATH=src "$GPY" scripts/run_plan.py --plan bm25 --dataset data/fixture \
        --config configs/retrieval.yaml --encoder stub --seed 0 \
        --out runs/bm25-fixture-seed0-warm )
  echo ">> G's real bm25 bundles: _external/gkdev/runs/bm25-fixture-seed0-warm/bundles.jsonl"
  # K's oracle reads G's bundles directly (EvidenceBundle == Bundle schema)
  "$KPY" -m mem27.oracle --dataset _external/gkdev/data/fixture \
      --runs _external/gkdev/runs/bm25-fixture-seed0-warm \
      --success-on note --k 5 --split all \
      --out runs/analysis/oracle_GREAL_bm25_fixture.json
  echo ">> scored G's REAL bm25 with K's oracle -> runs/analysis/oracle_GREAL_bm25_fixture.json"
  exit 0
fi

# ---- FULL real run (needs GPUs) ------------------------------------------------------
mk_venv _external/vgdev
VPY="$ROOT/_external/vgdev/.venv_x/bin/python"

# 2. V converts the real benchmark -> data/lme_s  (K already has the raw json)
mkdir -p _external/vgdev/data/raw/longmemeval
[ -f _external/vgdev/data/raw/longmemeval/longmemeval_s_cleaned.json ] || \
  ln -sf "$ROOT/data/raw/longmemeval_s.json" _external/vgdev/data/raw/longmemeval/longmemeval_s_cleaned.json
( cd _external/vgdev
  PYTHONPATH=src "$VPY" scripts/convert_lme_s.py --out data/lme_s
  # 3. V embeds (GPU), 4 shards + merge
  for s in 0 1 2 3; do
    PYTHONPATH=src "$VPY" scripts/embed_shards.py embed --data data/lme_s --shard $s --n-shards 4 \
        --out runs/_emb/shards &
  done; wait
  PYTHONPATH=src "$VPY" scripts/embed_shards.py merge --shards runs/_emb/shards --out runs/_emb/bge_base )

# 5. G runs all six real plans on V's data (dense/hybrid/traversal use the Qwen3 encoder -> GPU)
( cd _external/gkdev
  ln -sf "$ROOT/_external/vgdev/data/lme_s" data/lme_s
  for plan in bm25 dense hybrid summary_first one_hop bounded; do
    PYTHONPATH=src "$GPY" scripts/run_plan.py --plan $plan --dataset data/lme_s \
        --config configs/retrieval.yaml --seed 0 --out runs/${plan}-lme_s-seed0-warm
  done )

# 6. V's reader+judge -> answers.jsonl (GPU reader)
( cd _external/vgdev
  PYTHONPATH=src "$VPY" scripts/eval_runs.py \
      --runs $(for p in bm25 dense hybrid summary_first one_hop bounded; do echo "$ROOT/_external/gkdev/runs/$p-lme_s-seed0-warm"; done) \
      --data data/lme_s --split test --tag '' )

# 7. K's oracle scores G's REAL bundles + V's REAL labels (the literal planner §5 flip)
GRUNS=$(for p in bm25 dense hybrid summary_first one_hop bounded; do echo "_external/gkdev/runs/$p-lme_s-seed0-warm"; done)
"$KPY" -m mem27.oracle --dataset _external/vgdev/data/lme_s --runs $GRUNS \
    --success-on note --k 5 --split test --out runs/analysis/oracle_GREAL_evidence_test.json
"$KPY" -m mem27.oracle --dataset _external/vgdev/data/lme_s --runs $GRUNS \
    --labels _external/vgdev/answers.jsonl --split test --out runs/analysis/oracle_GREAL_qa_test.json
echo ">> §5 REAL flip complete: G's real plans + V's real data/labels scored by K's oracle."
echo "   runs/analysis/oracle_GREAL_{evidence,qa}_test.json"
