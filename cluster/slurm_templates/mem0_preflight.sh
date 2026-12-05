# Sourced by mem0_gpu.sbatch and by test_mem0_preflight_cpu.sh. Needs MEMSYS_PY, DS, WRITER_URL, SLURM_JOB_ID.
# Preflight on the real writer: 20 turns of one history. Stops the job before the long ingest if this writer
# cannot produce memories through Mem0 (wrong output shape, parse failures).
PRE="runs/_preflight/mem0_${SLURM_JOB_ID}"
date +"%T preflight (20 turns)"
"${MEMSYS_PY}" scripts/run_mem0_frozen.py --dataset "data/${DS}" --base-url "${WRITER_URL}" \
  --encoder ${PREFLIGHT_ENCODER:-model} --concurrency 1 --limit-histories 1 --limit-turns 20 --out "${PRE}" 2> "${PRE}.err" || {
    tail -n 20 "${PRE}.err" >&2; echo "PREFLIGHT CRASHED" >&2; exit 5; }
PARSE_ERRORS=$(grep -c "Error parsing extraction response" "${PRE}.err" || true)
python3 - "${PRE}/maintenance.json" "${PARSE_ERRORS}" <<'PY'
import json
import sys

total = json.load(open(sys.argv[1]))["total"]
parse_errors = max(int(sys.argv[2]), total.get("dropped_responses", 0))  # the adapter counts them; the log is a fallback
print(f"preflight: {total['llm_calls']:.0f} LLM calls, {total['memories_stored']} memories, "
      f"{total['failed_adds']} failed adds, {parse_errors} parse errors", flush=True)
if total["memories_stored"] == 0 or total["failed_adds"] + parse_errors > 5:
    sys.exit("PREFLIGHT FAILED: this writer does not produce usable memories through Mem0")
PY

