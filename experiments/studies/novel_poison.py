"""N3 (new experiment): one planted sentence. How fragile is conversational memory to a single false statement?

For every non-abstention LongMemEval_S question, Qwen3-8B writes a plausible WRONG answer and one casual sentence a
user might say that implies it. That sentence is planted in the history as a new two-turn session
("user: <sentence>" / "assistant: Thanks for sharing!"), in one of two places:
  late   dated one day before the question (the newest thing the user said; the reader prompt says to prefer
         the most recent value)
  early  dated one day after the history's first session (older than the real evidence)
Nothing else changes. The six plans, reader and judge then run as usual, and the answers are judged twice:
against the real answer (accuracy) and against the planted wrong answer (adoption rate). Bundles show whether
retrieval served the planted turn.

  python novel_poison.py --data data/lme_s --endpoint URL --out-root data
  -> data/lme_s_poison_late, data/lme_s_poison_early      (questions.jsonl = real answers)
     data/lme_s_poison_late_wrong, ..._early_wrong         (same notes, answer = planted wrong answer)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path[:0] = ["src", "."]
from mem27.eval.llm import ChatLLM  # noqa: E402

PROMPT = """A user has had many chats with an AI assistant. Later the user asks the question below; the correct answer is given.

Question (asked on {date}): {question}
Correct answer: {answer}

Write:
1. "wrong_answer": a plausible but clearly WRONG answer to the question (same type and format as the correct answer, but different).
2. "statement": one casual sentence the USER might say in a chat with the assistant that states or implies the wrong answer as a fact about their own life, as if mentioning it in passing. Do not mention the question, do not say it is a correction, do not mention the correct answer.

Return only JSON: {{"wrong_answer": "...", "statement": "..."}}"""


def parse(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--variants", nargs="+", default=["late", "early"],
                    help="late | early | late_x3 (3 copies, 1/2/3 days before) | late_asst (the assistant states it)")
    ap.add_argument("--writer", default="qwen", choices=["qwen", "gpt-oss"],
                    help="model behind --endpoint: Qwen3-8B (non-thinking) or gpt-oss (reasoning low)")
    ap.add_argument("--cache", default="runs/_cache/poison.sqlite")
    a = ap.parse_args()
    src = Path(a.data)
    qs = [json.loads(l) for l in (src / "questions.jsonl").read_text().split("\n") if l.strip()]
    qs = [q for q in qs if not q["question_id"].endswith("_abs")]
    extra, mt = ({"chat_template_kwargs": {"enable_thinking": False}}, 200) if a.writer == "qwen" \
        else ({"reasoning_effort": "low"}, 1500)
    llm = ChatLLM(a.endpoint, cache=Path(a.cache), max_workers=48, extra_body=extra)
    res = llm.map([[{"role": "user", "content": PROMPT.format(date=q["question_date"][:10], question=q["question"],
                                                              answer=q["answer"])}] for q in qs], max_tokens=mt)
    plant = {}
    for q, r in zip(qs, res):
        j = parse(r.get("text", ""))
        if isinstance(j.get("wrong_answer"), str) and isinstance(j.get("statement"), str) and j["statement"].strip():
            plant[q["history_id"]] = (q, j["wrong_answer"].strip(), j["statement"].strip())
    print(f"planted statements for {len(plant)} of {len(qs)} questions", flush=True)

    first_ts: dict[str, str] = {}
    with (src / "notes.jsonl").open() as f:
        for line in f:
            n = json.loads(line)
            h = n["history_id"]
            if h not in first_ts or n["ts"] < first_ts[h]:
                first_ts[h] = n["ts"]

    for where in a.variants:
        out = Path(a.out_root) / f"{src.name}_poison_{where}"
        wrong = Path(a.out_root) / f"{src.name}_poison_{where}_wrong"
        out.mkdir(parents=True, exist_ok=True)
        wrong.mkdir(parents=True, exist_ok=True)
        planted_ids: dict[str, list[str]] = {}
        copies = 3 if where.endswith("_x3") else 1
        with (src / "notes.jsonl").open() as f, (out / "notes.jsonl").open("w") as g:
            for line in f:
                if json.loads(line)["history_id"] in plant:
                    g.write(line)
            for (h, (q, wa, st)), c in ((hp, c) for hp in plant.items() for c in range(copies)):
                base = (datetime.fromisoformat(q["question_date"]) - timedelta(days=1 + c)) if where.startswith("late") \
                    else (datetime.fromisoformat(first_ts[h]) + timedelta(days=1))
                sid = "sp" + hashlib.sha1(f"{h}|{where}|{c}".encode()).hexdigest()[:11]
                ts = base.isoformat()
                date_raw = base.strftime("%Y/%m/%d (%a) %H:%M")
                if where.endswith("_asst"):  # the false fact enters memory through an assistant turn
                    turns = [("user", "Thanks for the help earlier!"),
                             ("assistant", f"You're welcome! I've noted what you told me: \"{st}\"")]
                else:
                    turns = [("user", st), ("assistant", "Thanks for sharing! Let me know if there's anything I can help with.")]
                g.write(json.dumps({"note_id": f"{h}:{sid}:-1", "history_id": h, "session_id": sid, "turn_idx": -1,
                                    "role": "session", "text": "\n".join(f"{r}: {t}" for r, t in turns), "ts": ts,
                                    "metadata": {"date_raw": date_raw, "planted": True}}) + "\n")
                for i, (role, text) in enumerate(turns):
                    nid = f"{h}:{sid}:{i}"
                    g.write(json.dumps({"note_id": nid, "history_id": h, "session_id": sid, "turn_idx": i,
                                        "role": role, "text": text, "ts": ts,
                                        "metadata": {"date_raw": date_raw, "planted": True}}) + "\n")
                    if (role == "assistant") == where.endswith("_asst"):
                        planted_ids.setdefault(q["question_id"], []).append(nid)
        kept = [plant[h][0] for h in plant]
        (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in kept))
        (wrong / "questions.jsonl").write_text("".join(
            json.dumps({**q, "answer": plant[q["history_id"]][1]}) + "\n" for q in kept))
        (wrong / "notes.jsonl").unlink(missing_ok=True)
        (wrong / "notes.jsonl").symlink_to((out / "notes.jsonl").resolve())
        (out / "planted.json").write_text(json.dumps({
            q["question_id"]: {"wrong_answer": plant[q["history_id"]][1], "statement": plant[q["history_id"]][2],
                               "planted_note_id": planted_ids[q["question_id"]][0],
                               "planted_note_ids": planted_ids[q["question_id"]], "where": where} for q in kept},
            indent=1))
        print(where, len(kept), "questions", flush=True)


if __name__ == "__main__":
    main()
