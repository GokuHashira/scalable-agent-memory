import json, glob
from collections import Counter

def parse_midfile(raw):
    """Objects are self-contained {...}. A mid-file chunk starts inside some object;
    scan until depth underflows below 0 (that closes the partial leading object), then
    brace-parse complete objects from depth 0."""
    objs = []
    depth = 0; started = False; start = None; instr = False; esc = False
    for j, c in enumerate(raw):
        if esc: esc = False; continue
        if c == "\\": esc = True; continue
        if c == '"': instr = not instr; continue
        if instr: continue
        if c == "{":
            if not started:
                continue  # still inside the leading partial object (not yet aligned)
            if depth == 0: start = j
            depth += 1
        elif c == "}":
            if not started:
                # this closes the leading partial object; next top-level { is a clean start
                started = True; depth = 0
                continue
            depth -= 1
            if depth == 0 and start is not None:
                objs.append(raw[start:j + 1]); start = None
    return objs

pool = {}
for p in sorted(glob.glob("_external/lme_m_raw/chunk_*.part")):
    raw = open(p, "rb").read().decode("utf-8", "ignore")
    for o in parse_midfile(raw):
        try:
            r = json.loads(o)
            if "question_id" in r and "haystack_sessions" in r:
                pool[r["question_id"]] = r
        except Exception:
            pass
recs = list(pool.values())
print("pooled unique M histories:", len(recs))
print("types:", dict(Counter(r.get("question_type") for r in recs)))
if recs:
    json.dump(recs, open("_external/lme_m_raw/m_prefix.json", "w"))
    print("wrote", len(recs))
