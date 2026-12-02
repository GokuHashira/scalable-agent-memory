import json, os, time

AG = "/fs/gamma-projects/audio/kajayaku/agents"
M = AG + "/runs/analysis/graphiti_locomo/maintenance.jsonl"
D = AG + "/runs/analysis/graphiti_locomo/detail.jsonl"
A = AG + "/runs/analysis/graphiti_locomo/agg.json"
LOG = AG + "/logs/graphiti_locomo.log"
# start from the current count so a monitor restart does not re-emit prior completions
seen = sum(1 for _ in open(M, errors="ignore")) if os.path.exists(M) else 0
t0 = time.time()
last_hb = 0.0
prev_logsz = -1
stall = 0


def count(path):
    try:
        return sum(1 for _ in open(path, errors="ignore"))
    except Exception:
        return 0


while True:
    rows = open(M, errors="ignore").read().splitlines() if os.path.exists(M) else []
    for l in rows[seen:]:
        try:
            r = json.loads(l)
            print("hist done: " + str(r.get("history_id")) + " turns=" + str(r.get("n_episodes_ingested"))
                  + " min=" + str(round((r.get("ingest_seconds") or 0) / 60, 1))
                  + " llm/turn=" + str(r.get("llm_calls_per_turn")) + " err=" + str(r.get("fatal_error")), flush=True)
        except Exception:
            pass
    seen = len(rows)
    if os.path.exists(A):
        print("RUN COMPLETE: agg.json written, " + str(seen) + " histories ingested", flush=True)
        break
    now = time.time()
    if now - last_hb >= 600:
        logsz = os.path.getsize(LOG) if os.path.exists(LOG) else 0
        growing = "growing" if logsz != prev_logsz else "NO-GROWTH"
        if logsz == prev_logsz:
            stall += 1
        else:
            stall = 0
        prev_logsz = logsz
        print("heartbeat: elapsed=" + str(round((now - t0) / 60)) + "m histories_done=" + str(seen)
              + " questions_scored=" + str(count(D)) + " log=" + growing
              + (" STALL=" + str(stall) if stall else ""), flush=True)
        last_hb = now
    time.sleep(60)
