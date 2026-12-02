#!/usr/bin/env bash
set +e
AG=/fs/gamma-projects/audio/kajayaku/agents
export HOME=$AG/.tmp/home VLLM_CACHE_ROOT=$AG/.cache/vllm XDG_CACHE_HOME=$AG/.cache/xdg TRITON_CACHE_DIR=$AG/.cache/triton TMPDIR=$AG/.tmp
# reader Qwen3-8B on GPU0:8000
HF_HOME=/fs/gamma-projects/audio/kajayaku/icml/prime-rl/.cache CUDA_VISIBLE_DEVICES=0 $AG/.venv_vllm11/bin/vllm serve Qwen/Qwen3-8B --port 8000 --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager > $AG/logs/vh_reader.log 2>&1 &
# judge gpt-oss on GPU1:8001
HF_HOME=$AG/.cache/hf CUDA_VISIBLE_DEVICES=1 $AG/.venv_vllm11/bin/vllm serve openai/gpt-oss-20b --port 8001 --gpu-memory-utilization 0.85 --max-model-len 8192 --enforce-eager > $AG/logs/vh_judge.log 2>&1 &
echo "servers starting on-node"
for i in $(seq 1 60); do
  r=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8000/health 2>/dev/null)
  j=$(curl -s -o /dev/null -w "%{http_code}" http://localhost:8001/health 2>/dev/null)
  [ "$r" = "200" ] && [ "$j" = "200" ] && { echo "BOTH_READY"; break; }
  sleep 10
done
cd $AG/_external/vgdev
RUNS=$(for p in bm25 dense hybrid summary_first one_hop bounded; do echo -n "$AG/_external/gkdev/runs/$p-lme_s_v-seed0-warm "; done)
$AG/_external/vgdev/.venv_v/bin/python scripts/eval_runs.py --runs $RUNS   --data $AG/data/lme_s_v --prompt configs/prompts/reader.txt   --reader-endpoint $AG/runs/vllm_endpoint.txt --judge-endpoint $AG/runs/vllm_judge_endpoint.txt   --j2-endpoint $AG/runs/endpoints/judge2 --official-judge j2 --split test --tag '' --workers 24
echo "VHARNESS_FULL_DONE"
pkill -f "vllm serve" 2>/dev/null || true
