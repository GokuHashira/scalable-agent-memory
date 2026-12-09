"""LoCoMo adapter: record mapping, evidence repair, abstention handling, and the split, on a hand-built sample."""

import json

from mem27.data.locomo import ABSTAIN_ANSWER, convert, convert_sample, evidence_ids, parse_locomo_date
from mem27.records import iter_jsonl

SAMPLE = {
    "sample_id": "conv-1",
    "conversation": {
        "speaker_a": "Ana",
        "speaker_b": "Ben",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [
            {"speaker": "Ana", "dia_id": "D1:1", "text": "I adopted a dog named Pim."},
            {"speaker": "Ben", "dia_id": "D1:2", "text": "Nice!", "blip_caption": "a photo of a dog"},
        ],
        "session_2_date_time": "9:05 am on 21 June, 2023",
        "session_2": [{"speaker": "Ben", "dia_id": "D2:1", "text": "I moved to Oslo last week."}],
        "session_3_date_time": "9:05 am on 22 June, 2023",
        "session_3": [],
    },
    "qa": [
        {"question": "What is Ana's dog called?", "answer": "Pim", "evidence": ["D1:1"], "category": 4},
        {"question": "When did Ben move?", "answer": 2023, "evidence": ["D2:1; D1:2"], "category": 2},
        {"question": "Where does Ben live?", "answer": "Oslo", "evidence": ["D:2:1", "D9:9"], "category": 1},
        {"question": "What is Ben's dog called?", "adversarial_answer": "Pim", "evidence": ["D1:1"], "category": 5},
    ],
}


def test_dates_and_evidence_ids():
    assert parse_locomo_date("1:56 pm on 8 May, 2023") == "2023-05-08T13:56:00"
    assert parse_locomo_date("12:09 am on 13 September, 2023") == "2023-09-13T00:09:00"
    assert evidence_ids(["D8:6; D9:17", "D:11:26", "D22:1 D22:2", "D", "D8:6"]) == [
        "D8:6",
        "D9:17",
        "D11:26",
        "D22:1",
        "D22:2",
    ]


def test_convert_sample_maps_turns_questions_and_abstention():
    notes, questions, audit, unresolved = convert_sample(SAMPLE)
    turns = [n for n in notes if n.turn_idx >= 0]
    parents = [n for n in notes if n.turn_idx < 0]
    assert [n.note_id for n in turns] == ["conv-1:s01:0", "conv-1:s01:1", "conv-1:s02:0"]
    assert len(parents) == 2  # the empty third session produces nothing
    assert turns[1].text == "Ben: Nice! [shared image: a photo of a dog]" and turns[1].role == "Ben"
    assert parents[0].text.startswith("Ana: I adopted") and turns[2].ts == "2023-06-21T09:05:00"

    single, temporal, multi, adversarial = questions
    assert single.gold_note_ids == ["conv-1:s01:0"] and single.gold_session_ids == ["s01"]
    assert single.question_type == "single-hop" and single.question_date == "2023-06-21T09:05:00"
    assert temporal.answer == "2023" and temporal.gold_note_ids == ["conv-1:s02:0", "conv-1:s01:1"]
    assert temporal.gold_session_ids == ["s01", "s02"]
    assert multi.gold_note_ids == ["conv-1:s02:0"] and unresolved == 1  # "D9:9" matches no turn

    assert adversarial.question_id.endswith("_abs") and adversarial.answer == ABSTAIN_ANSWER
    assert adversarial.gold_note_ids == [] and adversarial.question_type == "adversarial"
    assert audit[3]["adversarial_answer"] == "Pim"
    assert audit[3]["adversarial_evidence_note_ids"] == ["conv-1:s01:0"]
    assert "Pim" not in json.dumps([adversarial.__dict__])  # the distractor never reaches questions.jsonl


def test_convert_writes_contract_files_and_a_deterministic_split(tmp_path):
    many = [dict(SAMPLE, sample_id=f"conv-{i}") for i in range(10)]
    src = tmp_path / "locomo10.json"
    src.write_text(json.dumps(many))
    stats = convert(src, tmp_path / "data" / "locomo")
    again = convert(src, tmp_path / "data2" / "locomo")
    assert stats["n_questions"] == 40 and stats["n_turn_notes"] == 30 and stats["abstention"] == 10
    assert stats["split"] == {"dev": 8, "test": 32} and stats["evidence_ids_unresolved"] == 10
    assert stats["types"] == {"single-hop": 10, "temporal": 10, "multi-hop": 10, "adversarial": 10}
    rows = list(iter_jsonl(tmp_path / "data" / "locomo" / "questions.jsonl"))
    assert [r["split"] for r in rows] == [
        r["split"] for r in iter_jsonl(tmp_path / "data2" / "locomo" / "questions.jsonl")
    ]
    assert {r["question_type"] for r in rows if r["split"] == "dev"} == set(stats["types"])
    note_ids = {n["note_id"] for n in iter_jsonl(tmp_path / "data" / "locomo" / "notes.jsonl")}
    assert all(g in note_ids for r in rows for g in r["gold_note_ids"])
    assert (tmp_path / "data" / "_audit" / "locomo" / "questions_audit.jsonl").exists()
    assert again["split"] == stats["split"]
