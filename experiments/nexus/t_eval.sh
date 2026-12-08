#!/bin/bash
# Reader (Qwen3-8B, non-thinking, greedy) + judge (gpt-oss-20b, reasoning low) for one or more run directories.
#   t_eval.sh <dataset> <prompt> <split> <tag> <run>...
# >= 40 GB GPU: both servers on the GPU at once. Smaller GPU (A5000 24 GB): reader pass, then judge pass.
# Same cache names as scripts/eval_runs.py, so a rerun resumes from the response caches.
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
source $B/nexus/lib.sh
# gpt-oss-20b returns empty text under tensor parallel on A4000 pairs (sm86): always serve the judge on one GPU
judge_up() {  # judge_up <port>
  local g=${CUDA_VISIBLE_DEVICES:-0} per
  per=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${g%%,*} | sed -n 1p)
  if [[ "$g" != *,* ]]; then start_vllm openai/gpt-oss-20b "$1" 0.88 12288
  elif (( per >= 20000 )); then CUDA_VISIBLE_DEVICES=${g%%,*} start_vllm openai/gpt-oss-20b "$1" 0.88 12288
  else  # two 16 GB cards: gpt-oss does not fit one; tensor parallel without the custom all-reduce / CUDA graphs
    start_vllm openai/gpt-oss-20b "$1" 0.85 8192 --enforce-eager --disable-custom-all-reduce; fi
}
ds=$1 prompt=$2 split=$3 tag=$4; shift 4
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} | sed -n 1p)  # per GPU
ctag=nexus${tag:+_$tag}
sfx=${tag:+.$tag}
if (( mem >= 40000 )); then
  r=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.40 12288 --enable-prefix-caching)
  j=$(start_vllm openai/gpt-oss-20b $((SLOT_PORT + 1)) 0.40 12288)
  $PY_MAIN scripts/eval_runs.py --runs "$@" --data data/$ds --prompt $prompt --split $split --tag "$tag" \
    --reader-endpoint $r --judge-endpoint $j --j2-endpoint '' --workers 48 --cache-tag $ctag --reuse-answers
else
  r=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.88 12288 --enable-prefix-caching)
  for run in "$@"; do
    $PY_MAIN - "$run" <<EOF
import sys
sys.path[:0] = ["src", "."]
from pathlib import Path
from mem27.eval.reader import run_reader
run = sys.argv[1]
run_reader(run, "data/$ds", "$r", "$prompt", split="$split", order="chrono", max_tokens=None,
           out_name="answers$sfx.jsonl", think=False, workers=48,
           cache=f"runs/_cache/reader.$ctag.{Path(run).name}.sqlite", date_hints=False, reuse=True)
EOF
  done
  stop_vllm
  j=$(judge_up $((SLOT_PORT + 1)))
  $PY_MAIN scripts/eval_runs.py --runs "$@" --data data/$ds --prompt $prompt --split $split --tag "$tag" \
    --skip-reader --judge-endpoint $j --j2-endpoint '' --workers 48 --cache-tag $ctag
fi
# guard: a judge that answered with empty text scores everything wrong; fail so the task is retried
for run in "$@"; do $PY_MAIN $B/nexus/check_judge.py --file $run/answers$sfx.jsonl --max-empty 0.1; done
