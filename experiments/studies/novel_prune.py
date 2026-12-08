"""N5 (new experiment): delete half of the memory. Does an agent need to remember what *it* said?

Builds a copy of a LongMemEval dataset with every assistant turn removed (session-parent notes rebuilt from the
user turns only). Questions are unchanged; gold turns that were assistant turns are gone, so
single-session-assistant questions lose their evidence by construction and are reported separately.

  python novel_prune.py --data data/lme_s --out data/lme_s_useronly
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parents, user_turns = {}, defaultdict(list)
    kept = dropped = 0
    with (src / "notes.jsonl").open() as f, (out / "notes.tmp").open("w") as g:
        for line in f:
            n = json.loads(line)
            if n["turn_idx"] < 0:
                parents[(n["history_id"], n["session_id"])] = n
                continue
            if n["role"] == "assistant":
                dropped += 1
                continue
            kept += 1
            user_turns[(n["history_id"], n["session_id"])].append(n)
            g.write(line)
    with (out / "notes.jsonl").open("w") as g:
        for key, p in parents.items():
            us = sorted(user_turns.get(key, []), key=lambda n: n["turn_idx"])
            if not us:
                continue
            p = dict(p)
            p["text"] = "\n".join(f"user: {n['text']}" for n in us)
            g.write(json.dumps(p) + "\n")
        g.write((out / "notes.tmp").read_text())
    (out / "notes.tmp").unlink()
    kept_ids = {json.loads(l)["note_id"] for l in (out / "notes.jsonl").read_text().split("\n") if l.strip()}
    qs = [json.loads(l) for l in (src / "questions.jsonl").read_text().split("\n") if l.strip()]
    lost = 0
    with (out / "questions.jsonl").open("w") as g:
        for q in qs:
            before = len(q["gold_note_ids"])
            q["gold_note_ids"] = [x for x in q["gold_note_ids"] if x in kept_ids]
            lost += before > 0 and not q["gold_note_ids"]
            g.write(json.dumps(q) + "\n")
    info = {"source": str(src), "user_turns_kept": kept, "assistant_turns_dropped": dropped,
            "fraction_dropped": dropped / max(kept + dropped, 1), "questions_that_lost_all_gold_turns": lost}
    (out / "prune.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
