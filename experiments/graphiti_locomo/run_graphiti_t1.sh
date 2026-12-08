#!/usr/bin/env bash
# Graphiti-on-LoCoMo, frozen setup, writer temperature 1.0.
# One node with 4 GPUs (>=40 GB each): four writer vLLMs (one per GPU) + four
# adapter shards over the 10 LoCoMo histories, then a merge to
# bundles.jsonl + maintenance.json.
#
# Required env:  HF_HOME  (HuggingFace cache holding the pinned model revisions)
# Optional env:  VLLM     (vLLM 0.11.0 entrypoint, default: `vllm` on PATH)
#                PY       (python of the graphiti-core 0.31.2 venv, default: `python`)
# Launch under your scheduler/allocation, inside tmux, from anywhere, e.g.:
#   HF_HOME=... VLLM=... PY=... bash experiments/graphiti_locomo/run_graphiti_t1.sh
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
mkdir -p "$OUT" logs

# Balanced 4-way shard of the 10 histories (big conversations on separate GPUs).
GROUP=( "conv-47,conv-42,conv-26" "conv-48,conv-41,conv-30" "conv-43,conv-50" "conv-44,conv-49" )

echo "[$(date)] starting 4 writer vLLM servers (temp set per-request by adapter)"
wpids=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g "$VLLM" serve "$MODEL" --revision "$REV" --served-model-name "$MODEL" \
    --host 127.0.0.1 --port $((8000+g)) --gpu-memory-utilization 0.80 --max-model-len 32768 \
    > "logs/vllm_writer_gpu$g.log" 2>&1 &
  wpids+=($!)
done

echo "[$(date)] waiting for writers to answer"
for g in 0 1 2 3; do
  t=0
  until curl -s "http://127.0.0.1:$((8000+g))/v1/models" 2>/dev/null | grep -q Qwen3-8B; do
    sleep 10; t=$((t+10))
    if [ $t -ge 600 ]; then echo "[$(date)] [WARN] writer $g not up after ${t}s"; break; fi
  done
  if curl -s "http://127.0.0.1:$((8000+g))/v1/models" 2>/dev/null | grep -q Qwen3-8B; then
    echo "[$(date)] writer $g UP (port $((8000+g)))"
  else
    echo "[$(date)] writer $g DOWN (port $((8000+g))) -- see logs/vllm_writer_gpu$g.log"
  fi
done

echo "[$(date)] starting 4 adapter shards -> $OUT"
apids=()
for g in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$g "$PY" experiments/graphiti_locomo/graphiti_kuzu_frozen.py \
    --dataset data/locomo --out "$OUT" --base-url "http://127.0.0.1:$((8000+g))/v1" \
    --model "$MODEL" --histories "${GROUP[$g]}" --concurrency 3 \
    > "logs/graphiti_adapter_gpu$g.log" 2>&1 &
  apids+=($!)
  echo "[$(date)] adapter $g pid=$! histories=${GROUP[$g]}"
done

fail=0
for p in "${apids[@]}"; do wait "$p" || fail=1; done
echo "[$(date)] all adapters finished (fail=$fail)"

echo "[$(date)] merging partials -> bundles.jsonl + maintenance.json"
"$PY" experiments/graphiti_locomo/graphiti_kuzu_frozen.py --dataset data/locomo --out "$OUT" --merge-only
echo "[$(date)] MERGE DONE"
echo "bundles: $(wc -l < "$OUT/bundles.jsonl" 2>/dev/null) (expect 1986)"
echo "--- maintenance.json ---"; cat "$OUT/maintenance.json" 2>/dev/null

echo "[$(date)] stopping writer servers"
for p in "${wpids[@]}"; do kill "$p" 2>/dev/null || true; done
echo "[$(date)] FINISHED (adapter fail flag=$fail)"
