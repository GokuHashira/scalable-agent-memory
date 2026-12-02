#!/usr/bin/env bash
# Serve the frozen reader (Qwen3-8B, :8000) + judge (gpt-oss-20b, :8001) for rescoring.
set -euo pipefail
export AG=/fs/gamma-projects/audio/kajayaku/agents
cd "$AG"
export HOME=$AG/.tmp/home VLLM_CACHE_ROOT=$AG/.cache/vllm XDG_CACHE_HOME=$AG/.cache/xdg \
       TRITON_CACHE_DIR=$AG/.cache/triton TMPDIR=$AG/.tmp HF_HOME=$AG/.cache/hf \
       TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME" "$TMPDIR" logs
CUDA_VISIBLE_DEVICES=0 .venv_vllm11/bin/vllm serve Qwen/Qwen3-8B --port 8000 \
  --gpu-memory-utilization 0.88 --max-model-len 8192 --enforce-eager \
  >logs/rescore_reader.log 2>&1 &
CUDA_VISIBLE_DEVICES=1,2 .venv_vllm11/bin/vllm serve openai/gpt-oss-20b --port 8001 \
  --tensor-parallel-size 2 --gpu-memory-utilization 0.88 --max-model-len 8192 --enforce-eager \
  >logs/rescore_judge.log 2>&1 &
wait
