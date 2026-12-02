"""ETA for running Mem0 / A-Mem histories: writer requests served so far vs requests needed (turns x calls/turn)."""
import glob
import json
import os
import re
import time
from datetime import datetime

B = "/fs/nexus-projects/megascenesdata/mem27_v"
CALLS = {"mem0": 1.0, "amem": 2.0}
now = time.time()
rows = []
for f in sorted(glob.glob(f"{B}/queue/running/*.task.*")):
    name = os.path.basename(f).split(".task")[0]
    m = re.match(r"^\d+_(mem0|amem)_(.+)$", name)
    if not m:
        continue
    sysname, h = m.groups()
    notes = f"{B}/data/lme_m_20_h/{h}/notes.jsonl"
    turns = sum(1 for l in open(notes) if '"turn_idx": -1' not in l)
    logs = sorted(glob.glob(f"{B}/logs/tasks/{name}.vllm.*.log"), key=os.path.getmtime)
    if not logs:
        continue
    log = logs[-1]
    txt = open(log, errors="ignore").read()
    n = txt.count("POST /v1/chat/completions")
    tlog = open(f"{B}/logs/tasks/{name}.log", errors="ignore").read()
    ups = re.findall(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) \[\S+ job=\d+\] vLLM \S+ up at", tlog)
    start = datetime.strptime(ups[-1], "%Y-%m-%d %H:%M:%S").timestamp() if ups else os.path.getctime(log)
    need = turns * CALLS[sysname]
    el = max(now - start, 60)
    rate = n / el
    left = (need - n) / rate if rate > 0 else float("inf")
    gpu = re.findall(r"start on (.+)", tlog)[-1] if re.findall(r"start on (.+)", tlog) else "?"
    rows.append((sysname, h, n, int(need), n / need, el / 3600, left / 3600, gpu.strip()[:30]))
for r in sorted(rows):
    eta = datetime.fromtimestamp(now + r[6] * 3600).strftime("%a %H:%M") if r[6] != float("inf") else "?"
    print(f"{r[0]:5s} {r[1]:15s} {r[2]:6d}/{r[3]:6d} ({r[4]:5.1%}) running {r[5]:4.1f} h, left {r[6]:5.1f} h -> {eta}  [{r[7]}]")
pend = [os.path.basename(f) for f in glob.glob(f"{B}/queue/pending/*.task")]
print("pending:", sorted(pend))
