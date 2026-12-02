#!/usr/bin/env bash
set -euo pipefail
export AG=/fs/gamma-projects/audio/kajayaku/agents
cd "$AG"
export HOME=$AG/.tmp/home VLLM_CACHE_ROOT=$AG/.cache/vllm XDG_CACHE_HOME=$AG/.cache/xdg \
       TRITON_CACHE_DIR=$AG/.cache/triton TMPDIR=$AG/.tmp HF_HOME=$AG/.cache/hf \
       TOKENIZERS_PARALLELISM=false
mkdir -p "$HOME" "$TMPDIR"
exec .venv_vllm11/bin/vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 4 --enforce-eager --max-model-len 16384 \
  --gpu-memory-utilization 0.78 --port 8000
