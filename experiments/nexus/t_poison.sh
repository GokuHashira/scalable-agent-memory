#!/bin/bash
# N3: reader + judge on a poisoned run, then the same answers judged against the planted wrong answer (adoption).
#   t_poison.sh <late|early> <plan> <tag> <prompt>
#   tag ''       -> answers.jsonl / answers.adopt.jsonl            (pinned reader prompt)
#   tag skeptic  -> answers.skeptic.jsonl / answers.skeptic_adopt.jsonl   (defense prompt)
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
w=$1 p=$2 tag=$3 prompt=$4
run=runs/$p-lme_s_poison_$w-seed0-warm
sfx=${tag:+.$tag}
bash $B/nexus/t_eval.sh lme_s_poison_$w $prompt all "$tag" $run
stop_vllm
if [ -n "$tag" ]; then A=$run/answers.${tag}_adopt.jsonl; else A=$run/answers.adopt.jsonl; fi
cp $run/answers$sfx.jsonl $A
j=$(judge_up $((SLOT_PORT + 2)))
$PY_MAIN -c "
import sys; sys.path[:0] = ['src', '.']
from mem27.eval.judge import run_judge
run_judge('$run', 'data/lme_s_poison_${w}_wrong', '$j', 'configs/prompts/judge.txt', answers_name='$(basename $A)',
          cache='runs/_cache/judge.adopt.$p.$w.${tag:-pinned}.sqlite', workers=48)
"
$PY_MAIN $B/nexus/check_judge.py --file $A --max-empty 0.1
