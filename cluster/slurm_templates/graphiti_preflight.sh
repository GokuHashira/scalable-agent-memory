# Sourced by graphiti_gpu.sbatch and by test_graphiti_cpu.sh. Needs GRAPHITI_PY, DS, WRITER_URL, SLURM_JOB_ID.
# Preflight on the real writer: the first PREFLIGHT_TURNS (20) turns of one history through Graphiti. Stops the job
# before the long ingest if Graphiti cannot build anything usable with this writer: no entities or no facts, more
# than 5 failed episodes or unusable responses, or replies so long that structured decoding is running away.
PRE="runs/_preflight/graphiti_${SLURM_JOB_ID}"
mkdir -p runs/_preflight
date +"%T preflight (${PREFLIGHT_TURNS:-20} turns)"
"${GRAPHITI_PY}" scripts/run_graphiti_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" \
  --encoder ${PREFLIGHT_ENCODER:-model} --concurrency 1 --limit-histories 1 --limit-turns "${PREFLIGHT_TURNS:-20}" \
  --out "${PRE}" > "${PRE}.log" 2>&1 || { tail -n 20 "${PRE}.log" >&2; echo "PREFLIGHT CRASHED" >&2; exit 5; }
tail -n 25 "${PRE}.log"
python3 - "${PRE}/maintenance.json" <<'PY'
import json
import sys

report = json.load(open(sys.argv[1]))
total = report["total"]
calls = max(total["llm_calls"], 1)
print(f"preflight: {report['turns']} turns, {total['llm_calls']:.0f} LLM calls "
      f"({total['llm_calls'] / max(report['turns'], 1):.1f} per turn), {total['entities']} entities, "
      f"{total['facts_extracted']} facts, {total['failed_episodes']} failed episodes, "
      f"{total['unusable_responses']} unusable responses, {total['llm_prompt_tokens'] / calls:.0f} prompt and "
      f"{total['llm_completion_tokens'] / calls:.0f} completion tokens per call, "
      f"{total['llm_seconds'] / calls:.1f} s per call, {total['build_seconds']:.0f} s", flush=True)
problems = []
if report["failed_histories"]:
    problems.append(f"history failed: {report['per_history'][0].get('error')}")
if total["entities"] == 0 or total["facts_extracted"] == 0:
    problems.append("no entities or no facts extracted")
if total["failed_episodes"] + total["unusable_responses"] > 5:
    problems.append("more than 5 failed episodes / unusable responses")
if total["llm_completion_tokens"] / calls > 3000:
    problems.append("replies average over 3,000 tokens: structured decoding is probably padding or looping")
if problems:
    sys.exit("PREFLIGHT FAILED: " + "; ".join(problems))
PY
