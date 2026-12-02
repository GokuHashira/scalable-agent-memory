#!/usr/bin/env bash
set -e
AG=/fs/gamma-projects/audio/kajayaku/agents
export HOME=$AG/.tmp/home HF_HOME=$AG/.cache/hf XDG_CACHE_HOME=$AG/.cache
export VLLM_CACHE_ROOT=$AG/.cache/vllm TRITON_CACHE_DIR=$AG/.cache/triton TMPDIR=$AG/.tmp
export CUDA_VISIBLE_DEVICES=0
pkill -9 -f 'vllm serve' 2>/dev/null || true; sleep 2
# start server IN THIS STEP
$AG/.venv_vllm11/bin/vllm serve openai/gpt-oss-20b --port 8000 --gpu-memory-utilization 0.80 \
  --max-model-len 32768 --enforce-eager > $AG/logs/vllm_combined.log 2>&1 &
VPID=$!
echo "server pid $VPID; waiting for ready..."
for i in $(seq 1 60); do
  curl -s -o /dev/null -w '' http://localhost:8000/health 2>/dev/null && \
    [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8000/health)" = "200" ] && { echo "READY ~$((i*15))s"; break; }
  sleep 15
done
export CAP=30 NQ=8
$AG/.venv_mem0/bin/python $AG/k_mem0_eval.py
echo "EVAL_DONE; stopping server"
kill -9 $VPID 2>/dev/null || true
