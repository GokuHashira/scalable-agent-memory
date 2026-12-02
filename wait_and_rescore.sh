#!/usr/bin/env bash
set -uo pipefail
export AG=/fs/gamma-projects/audio/kajayaku/agents
cd "$AG"
export HOME=$AG/.tmp/home HF_HOME=$AG/.cache/hf TMPDIR=$AG/.tmp TOKENIZERS_PARALLELISM=false
H='Authorization: Bearer sk-local'
deadline=$(( $(date +%s) + 1200 ))
until curl -sf http://localhost:8000/v1/models -H "$H" >/dev/null && \
      curl -sf http://localhost:8001/v1/models -H "$H" >/dev/null; do
  [ $(date +%s) -gt $deadline ] && { echo "TIMEOUT waiting for servers"; exit 1; }
  sleep 10
done
echo "both servers ready at $(date '+%H:%M:%S')"
.venv/bin/python k_graphiti_locomo_rescore.py \
  --reader-url http://localhost:8000/v1 --reader-model Qwen/Qwen3-8B \
  --judge-url http://localhost:8001/v1 --judge-model openai/gpt-oss-20b --workers 24
