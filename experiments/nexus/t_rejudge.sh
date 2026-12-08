#!/bin/bash
# Re-judge runs whose cached verdicts are empty (judge on an A4000 pair). Keeps the reader answers.
#   t_rejudge.sh <dataset> <tag> <run>...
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
ds=$1 tag=$2; shift 2
ctag=nexus${tag:+_$tag}; sfx=${tag:+.$tag}
for run in "$@"; do rm -f runs/_cache/judge.$ctag.$(basename $run).sqlite; done
j=$(judge_up $((SLOT_PORT + 1)))
$PY_MAIN scripts/eval_runs.py --runs "$@" --data data/$ds --tag "$tag" --skip-reader --judge-endpoint $j \
  --j2-endpoint '' --workers 48 --cache-tag $ctag
for run in "$@"; do $PY_MAIN $B/nexus/check_judge.py --file $run/answers$sfx.jsonl --max-empty 0.1; done
