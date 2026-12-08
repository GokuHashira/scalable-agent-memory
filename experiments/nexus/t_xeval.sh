#!/bin/bash
# Reader + judge for Dec 2 follow-up runs; on a poisoned dataset also judges the same answers against the planted
# wrong answer (adoption), like t_poison.sh.
#   t_xeval.sh <dataset> <prompt> <wrong_dataset|-> <run>...
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
source $B/nexus/lib.sh
ds=$1 prompt=$2 wrong=$3; shift 3
bash $B/nexus/t_eval.sh $ds $prompt all '' "$@"
[ "$wrong" = - ] && exit 0
stop_vllm
j=$(judge_up $((SLOT_PORT + 2)))
for run in "$@"; do
  cp $run/answers.jsonl $run/answers.adopt.jsonl
  $PY_MAIN -c "
import sys; sys.path[:0] = ['src', '.']
from mem27.eval.judge import run_judge
run_judge('$run', 'data/$wrong', '$j', 'configs/prompts/judge.txt', answers_name='answers.adopt.jsonl',
          cache='runs/_cache/judge.adopt.$(basename $run).sqlite', workers=48)
"
  $PY_MAIN $B/nexus/check_judge.py --file $run/answers.adopt.jsonl --max-empty 0.1
done
