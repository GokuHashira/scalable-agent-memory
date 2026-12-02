#!/usr/bin/env bash
set -euo pipefail
export AG=/fs/gamma-projects/audio/kajayaku/agents
cd "$AG"
export HOME=$AG/.tmp/home VLLM_CACHE_ROOT=$AG/.cache/vllm XDG_CACHE_HOME=$AG/.cache/xdg \
       TRITON_CACHE_DIR=$AG/.cache/triton TMPDIR=$AG/.tmp HF_HOME=$AG/.cache/hf \
       TOKENIZERS_PARALLELISM=false
.venv_graphiti/bin/python graphiti/run_graphiti_locomo.py \
  --max-episodes 0 --num-results 20 --concurrency 10 --embed-gpus 0,1,2,3 \
  --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-7B-Instruct --resume
