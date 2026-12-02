"""Standalone LoCoMo -> data/locomo/{questions,notes}.jsonl in the field contract the
Graphiti runner reads (history_id, note_id, turn_idx, session_id, ts, role, text,
metadata.session_idx; question_id, history_id, question_type, split, question, answer,
gold_session_ids, gold_note_ids). No mem27 dependency. Categories 1-4 kept (5=adversarial
dropped, no in-conversation answer). One history per conversation (history_id=sample_id)."""
import json, re
from datetime import datetime
from pathlib import Path

AG = Path("/fs/gamma-projects/audio/kajayaku/agents")
RAW = AG / "_external" / "locomo_raw" / "locomo10.json"
OUT = AG / "data" / "locomo"
OUT.mkdir(parents=True, exist_ok=True)
CATS = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}


def parse_dt(raw):
    raw = (raw or "").strip()
    for fmt in ("%I:%M %p on %d %B, %Y", "%I:%M %p on %d %B %Y"):
        try:
            return datetime.strptime(raw, fmt).isoformat()
        except Exception:
            pass
    return "2023-01-01T00:00:00"


def sess_num(dia_id):  # "D12:3" -> 12
    m = re.match(r"D(\d+):(\d+)", str(dia_id))
    return (int(m.group(1)), int(m.group(2))) if m else (0, 0)


data = json.load(open(RAW))
notes, questions = [], []
for s in data:
    hid = s["sample_id"]
    conv = s["conversation"]
    sess_keys = sorted((k for k in conv if re.fullmatch(r"session_\d+", k)),
                       key=lambda k: int(k.split("_")[1]))
    last_date = parse_dt(conv.get(f"{sess_keys[-1]}_date_time", "")) if sess_keys else "2023-01-01T00:00:00"
    for sk in sess_keys:
        snum = int(sk.split("_")[1])
        ts = parse_dt(conv.get(f"{sk}_date_time", ""))
        turns = conv[sk]
        if not isinstance(turns, list):
            continue
        parent_texts = []
        for t in turns:
            dia = t.get("dia_id") or f"D{snum}:{len(parent_texts)+1}"
            _, turn_idx = sess_num(dia)
            body = (t.get("text") or "").strip()
            cap = (t.get("blip_caption") or "").strip()
            if cap:
                body = f"{body} [shared image: {cap}]".strip()
            notes.append({
                "history_id": hid, "note_id": dia, "turn_idx": turn_idx,
                "session_id": f"D{snum}", "ts": ts,
                "role": t.get("speaker", ""), "text": body,
                "metadata": {"session_idx": snum},
            })
            parent_texts.append(f"{t.get('speaker','')}: {body}")
    # questions
    qi = 0
    for qa in s.get("qa", []):
        cat = qa.get("category")
        if cat == 5 or "question" not in qa or qa.get("answer") is None:
            continue
        ev = [e for e in (qa.get("evidence") or []) if re.match(r"D\d+:\d+", str(e))]
        if not ev:
            continue
        gold_sess = sorted({f"D{sess_num(e)[0]}" for e in ev})
        questions.append({
            "question_id": f"{hid}:q{qi}", "history_id": hid,
            "question_type": CATS.get(cat, str(cat)), "split": "test",
            "question": qa["question"], "answer": str(qa["answer"]),
            "question_date": last_date,
            "gold_session_ids": gold_sess, "gold_note_ids": ev,
        })
        qi += 1

with (OUT / "notes.jsonl").open("w") as f:
    for n in notes:
        f.write(json.dumps(n) + "\n")
with (OUT / "questions.jsonl").open("w") as f:
    for q in questions:
        f.write(json.dumps(q) + "\n")

from collections import Counter
hc = Counter(n["history_id"] for n in notes)
qc = Counter(q["question_type"] for q in questions)
print(f"histories={len(hc)} notes={len(notes)} questions={len(questions)}")
print("turns/history:", dict(sorted(((h, c) for h, c in hc.items()))))
print("question types:", dict(qc))
print("wrote", OUT)
