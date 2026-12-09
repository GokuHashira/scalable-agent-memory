#!/usr/bin/env bash
# Recovery run for a single history (default conv-43), used when one conversation
# stalls in the first pass (a CPU-bound graphiti/Kuzu loop, no LLM calls). One
# writer on GPU 0, one adapter, concurrency 1. The other histories keep their
# existing partials in runs/graphiti-locomo-t1/partial/. When the history
# finishes, merge all partials -> bundles.jsonl + maintenance.json.
#
# Required env:  HF_HOME  (HuggingFace cache holding the pinned model revisions)
# Optional env:  VLLM     (vLLM 0.11.0 entrypoint, default: `vllm` on PATH)
#                PY       (python of the graphiti-core 0.31.2 venv, default: `python`)
#                HIST     (history id to recover, default: conv-43)
# Launch from anywhere, e.g.:
#   HF_HOME=... VLLM=... PY=... HIST=conv-43 bash experiments/graphiti_locomo/run_conv43.sh
set -uo pipefail
cd "$(dirname "$0")/../.."   # repo root (uses src/, data/, runs/, logs/ from there)

: "${HF_HOME:?set HF_HOME to your HuggingFace cache}"
export HF_HOME
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export EMBEDDING_DIM=1024
export PYTHONPATH=src
export OMP_NUM_THREADS=2

VLLM="${VLLM:-vllm}"
PY="${PY:-python}"
MODEL=Qwen/Qwen3-8B
REV=b968826d9c46dd6066d109eabc6255188de91218
OUT=runs/graphiti-locomo-t1
HIST="${HIST:-conv-43}"
mkdir -p "$OUT" logs

echo "[$(date)] starting writer on GPU 0 :8000"
CUDA_VISIBLE_DEVICES=0 "$VLLM" serve "$MODEL" --revision "$REV" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.80 --max-model-len 32768 \
  > logs/vllm_writer_conv43.log 2>&1 &
WPID=$!

t=0
until curl -s "http://127.0.0.1:8000/v1/models" 2>/dev/null | grep -q Qwen3-8B; do
  sleep 10; t=$((t+10)); [ $t -ge 600 ] && { echo "[$(date)] writer not up"; break; }
done
echo "[$(date)] writer up after ${t}s; ingesting $HIST (concurrency 1)"

CUDA_VISIBLE_DEVICES=0 "$PY" experiments/graphiti_locomo/graphiti_kuzu_frozen.py \
  --dataset data/locomo --out "$OUT" --base-url "http://127.0.0.1:8000/v1" \
  --model "$MODEL" --histories "$HIST" --concurrency 1 \
  > "logs/graphiti_adapter_${HIST}_rerun.log" 2>&1
rc=$?
echo "[$(date)] $HIST adapter exited rc=$rc"

echo "[$(date)] merging all partials"
"$PY" experiments/graphiti_locomo/graphiti_kuzu_frozen.py --dataset data/locomo --out "$OUT" --merge-only
echo "[$(date)] MERGE DONE"
echo "bundles: $(wc -l < "$OUT/bundles.jsonl" 2>/dev/null) (expect 1986)"
echo "--- maintenance.json ---"; cat "$OUT/maintenance.json" 2>/dev/null
kill "$WPID" 2>/dev/null || true
echo "[$(date)] RECOVERY RUN FINISHED (rc=$rc)"
