"""LoCoMo (Maharana et al., ACL 2024) -> notes.jsonl + questions.jsonl, in the same contract as LongMemEval.

Source: `locomo10.json` from https://github.com/snap-research/locomo (CC BY-NC 4.0; downloaded, never committed).
Ten two-speaker conversations of 19-32 sessions, 1,986 questions.

Mapping
- One history per conversation (history_id = sample_id), shared by all of its questions.
- One Note per turn: note_id = "<sample>:s<NN>:<turn_idx>", role = the speaker's name, ts = the session
  date. The text is "<speaker>: <utterance>": questions name the speakers ("When did Caroline ..."), so who said
  a turn is part of its content. A shared image is represented by its caption, appended as
  "[shared image: ...]" (text-only setting).
- One session-parent Note per session (turn_idx = -1, text = the concatenated turns).
- question_type from the LoCoMo category: 1 multi-hop, 2 temporal, 3 open-domain, 4 single-hop, 5 adversarial.
- gold_note_ids = the `evidence` dialogue ids. A few are malformed in the release ("D8:6; D9:17", "D:11:26");
  they are split and repaired where possible, and the ones that still match no turn are counted in stats.json.
- Adversarial questions have no answer in the conversation: they get the "_abs" id suffix used for abstention
  throughout the harness, an abstention reference answer and no gold evidence. Their distractor answer and
  evidence go to the audit file only.
- question_date = the last session's date (LoCoMo questions are asked after the whole conversation).

Split: stratified by (question type, abstention), seed 0, 20% dev, the same procedure as LongMemEval.

Usage:
  python -m mem27.data.locomo --src raw/locomo/locomo10.json --out data/locomo
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from mem27.data.longmemeval import is_abstention, stratified_split
from mem27.records import Note, Question, write_jsonl

CATEGORIES = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
ABSTAIN_ANSWER = "The conversation does not contain this information."
_SESSION_KEY = re.compile(r"^session_(\d+)$")
_DIA_ID = re.compile(r"D:?(\d+):(\d+)")


def parse_locomo_date(raw: str) -> str:
    """'1:56 pm on 8 May, 2023' -> '2023-05-08T13:56:00'."""
    return datetime.strptime(raw.strip(), "%I:%M %p on %d %B, %Y").isoformat()


def evidence_ids(raw: Iterable[str]) -> list[str]:
    """Normalised dialogue ids ("D3:11") from the evidence field, tolerating joined and mistyped entries."""
    found: list[str] = []
    for entry in raw:
        for session, turn in _DIA_ID.findall(str(entry)):
            dia = f"D{int(session)}:{int(turn)}"
            if dia not in found:
                found.append(dia)
    return found


def turn_text(turn: dict) -> str:
    text = (turn.get("text") or "").strip()
    caption = (turn.get("blip_caption") or "").strip()
    body = f"{text} [shared image: {caption}]" if caption else text
    return f"{turn['speaker']}: {body}"


def convert_sample(sample: dict) -> tuple[list[Note], list[Question], list[dict], int]:
    """Notes, questions and audit rows for one conversation, plus the number of unresolvable evidence ids."""
    history = sample["sample_id"]
    conversation = sample["conversation"]
    numbers = sorted(int(m.group(1)) for key in conversation if (m := _SESSION_KEY.match(key)))
    notes: list[Note] = []
    note_of_dia: dict[str, str] = {}
    last_ts = ""
    for number in numbers:
        turns = conversation[f"session_{number}"]
        if not turns:
            continue
        sid = f"s{number:02d}"
        date_raw = conversation[f"session_{number}_date_time"]
        ts = parse_locomo_date(date_raw)
        last_ts = max(last_ts, ts)
        meta = {"date_raw": date_raw, "session_idx": number, "n_turns": len(turns)}
        for idx, turn in enumerate(turns):
            nid = f"{history}:{sid}:{idx}"
            note_of_dia[turn["dia_id"]] = nid
            notes.append(
                Note(
                    note_id=nid,
                    history_id=history,
                    session_id=sid,
                    turn_idx=idx,
                    role=turn["speaker"],
                    text=turn_text(turn),
                    ts=ts,
                    metadata={**meta, "dia_id": turn["dia_id"]},
                )
            )
        parent = "\n".join(turn_text(turn) for turn in turns)
        notes.append(
            Note(
                note_id=f"{history}:{sid}:-1",
                history_id=history,
                session_id=sid,
                turn_idx=-1,
                role="session",
                text=parent,
                ts=ts,
                metadata=dict(meta),
            )
        )
    questions: list[Question] = []
    audit: list[dict] = []
    unresolved = 0
    for idx, qa in enumerate(sample["qa"]):
        category = int(qa["category"])
        adversarial = category == 5
        qid = f"{history}_q{idx:03d}" + ("_abs" if adversarial else "")
        wanted = evidence_ids(qa.get("evidence") or [])
        gold = [note_of_dia[dia] for dia in wanted if dia in note_of_dia]
        if not adversarial:
            unresolved += len(wanted) - len(gold) + (0 if wanted or not qa.get("evidence") else 1)
        audit.append(
            {
                "question_id": qid,
                "category": category,
                "evidence_raw": qa.get("evidence") or [],
                "adversarial_answer": qa.get("adversarial_answer"),
                "adversarial_evidence_note_ids": gold if adversarial else [],
            }
        )
        if adversarial:
            gold = []
        questions.append(
            Question(
                question_id=qid,
                history_id=history,
                question_type=CATEGORIES[category],
                question=qa["question"],
                question_date=last_ts,
                answer=ABSTAIN_ANSWER if adversarial else str(qa["answer"]),
                gold_session_ids=sorted({nid.rsplit(":", 1)[0].split(":", 1)[1] for nid in gold}),
                gold_note_ids=gold,
                split="",
            )
        )
    return notes, questions, audit, unresolved


def convert(src: str | Path, out: str | Path, dev_frac: float = 0.2, seed: int = 0, count_tokens: bool = True) -> dict:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    audit_dir = out.parent / "_audit" / out.name
    audit_dir.mkdir(parents=True, exist_ok=True)
    samples = json.loads(Path(src).read_text())
    notes: list[Note] = []
    questions: list[Question] = []
    audit: list[dict] = []
    unresolved = 0
    for sample in samples:
        sample_notes, sample_questions, sample_audit, missing = convert_sample(sample)
        notes += sample_notes
        questions += sample_questions
        audit += sample_audit
        unresolved += missing
    split = stratified_split(questions, n_dev=round(dev_frac * len(questions)), seed=seed)
    for question in questions:
        question.split = split[question.question_id]
    write_jsonl(out / "notes.jsonl", notes)
    write_jsonl(out / "questions.jsonl", questions)
    write_jsonl(audit_dir / "questions_audit.jsonl", audit)
    turns = [n for n in notes if n.turn_idx >= 0]
    answerable = [q for q in questions if not is_abstention(q.question_id)]
    stats = {
        "source": str(src),
        "n_histories": len(samples),
        "n_questions": len(questions),
        "n_notes": len(notes),
        "n_turn_notes": len(turns),
        "n_session_notes": len(notes) - len(turns),
        "split": dict(Counter(q.split for q in questions)),
        "types": dict(Counter(q.question_type for q in questions)),
        "abstention": len(questions) - len(answerable),
        "questions_without_gold_turns": sum(not q.gold_note_ids for q in answerable),
        "evidence_ids_unresolved": unresolved,
        "mean_gold_turns": sum(len(q.gold_note_ids) for q in answerable) / max(1, len(answerable)),
        "mean_gold_sessions": sum(len(q.gold_session_ids) for q in answerable) / max(1, len(answerable)),
    }
    if count_tokens:
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        per_history: Counter = Counter()
        for note in turns:
            per_history[note.history_id] += len(enc.encode(note.text, disallowed_special=()))
        sizes = sorted(per_history.values())
        stats["history_tokens_cl100k"] = {
            "mean": sum(sizes) / len(sizes),
            "min": sizes[0],
            "median": sizes[len(sizes) // 2],
            "max": sizes[-1],
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Convert LoCoMo to the mem27 notes/questions contract.")
    parser.add_argument("--src", required=True, help="locomo10.json")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dev-frac", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-tokens", action="store_true")
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.src, args.out, args.dev_frac, args.seed, not args.no_tokens), indent=2))


if __name__ == "__main__":
    main()
