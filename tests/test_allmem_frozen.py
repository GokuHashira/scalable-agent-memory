"""All-Mem adapter on the frozen setup: bundles in the shared contract for both retrieval settings, and cost
accounting per ingested turn, exercised without a model server (fake LLM) or a GPU (stub encoder)."""

import json

from mem27.baselines.allmem_frozen import BUDGET_MATCHED, PLAN, main
from mem27.baselines.common import CostLLM, CountingEncoder, turn_text
from mem27.retrieval.encoder import StubEncoder
from mem27.schema import Note, read_jsonl


def write_dataset(root, sessions=6, turns=8):
    notes, questions = [], []
    for history in ("h1", "h2"):
        for s in range(sessions):
            for t in range(turns):
                speaker = "Ana" if t % 2 == 0 else "Ben"
                notes.append(
                    {
                        "note_id": f"{history}:s{s:02d}:{t}",
                        "history_id": history,
                        "session_id": f"s{s:02d}",
                        "turn_idx": t,
                        "role": speaker,
                        "text": f"{speaker}: topic{s} detail{t} about project{s * turns + t} in {history}",
                        "ts": f"2024-01-{s + 1:02d}T10:00:00",
                    }
                )
        for q in range(3):
            questions.append(
                {
                    "question_id": f"{history}_q{q}",
                    "history_id": history,
                    "question_type": "single-hop",
                    "question": f"What about project{q * 9} in {history}?",
                    "question_date": "2024-02-01T00:00:00",
                    "answer": "x",
                    "gold_session_ids": [],
                    "gold_note_ids": [],
                    "split": "test",
                }
            )
    root.mkdir(parents=True)
    (root / "notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    (root / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in questions) + "\n")
    return len(notes), len(questions)


def test_allmem_adapter_writes_both_settings_and_counts_cost(tmp_path):
    n_notes, n_questions = write_dataset(tmp_path / "data" / "toy")
    out = tmp_path / "runs" / "allmem-toy"
    report = main(["--dataset", str(tmp_path / "data" / "toy"), "--out", str(out), "--fake-llm", "--encoder", "stub"])
    paper = list(read_jsonl(out / "bundles.jsonl"))
    matched = list(read_jsonl(tmp_path / "runs" / "allmem_k20-toy" / "bundles.jsonl"))
    assert len(paper) == len(matched) == n_questions
    assert {b["plan"] for b in paper} == {PLAN} and {b["plan"] for b in matched} == {BUDGET_MATCHED}
    for small, large in zip(paper, matched, strict=True):
        assert small["question_id"] == large["question_id"]
        assert 0 < len(small["note_ids"]) <= 10 and len(large["note_ids"]) == 20  # paper setting vs the 20-turn budget
        assert len(small["note_ids"]) == len(small["passages"]) == len(small["scores"])
        assert large["total_tokens"] <= 2048 and set(small["note_ids"]) <= set(large["note_ids"])
        assert all(nid.startswith(small["question_id"].split("_")[0]) for nid in large["note_ids"])  # own history only

    assert report["turns"] == n_notes and report["histories"] == 2
    per_turn = report["per_turn"]
    assert per_turn["embedded_texts_per_turn"] == 1.0  # one embedding per turn when no operator fires
    assert per_turn["llm_calls_per_turn"] == 8 / n_notes  # one diagnosis call per 12-turn batch, 4 batches a history
    assert per_turn["llm_prompt_tokens_per_turn"] == 0.0  # the fake LLM reports no tokens
    assert per_turn["links_per_turn"] > 0
    assert sum(h["cost"]["embedded_texts"] for h in report["per_history"]) == n_notes  # no double counting
    saved = json.loads((out / "maintenance.json").read_text())
    assert saved["per_turn"] == per_turn and saved["writer_model"] == "fake-llm"


def test_cost_helpers():
    llm = CostLLM(None, fake=True)
    scoped = llm.scoped()
    assert scoped.chat("s", "u", 16) == "{}" and scoped.chat("s", "u", 16) == "{}"
    assert scoped.usage.snapshot()["llm_calls"] == 2 and llm.usage.snapshot()["llm_calls"] == 2
    assert llm.scoped().usage.snapshot()["llm_calls"] == 0  # a new scope starts from zero

    encoder = CountingEncoder(StubEncoder())
    encoder.encode_passages(["a", "b"])
    encoder.encode_queries(["q"])  # queries are not maintenance cost
    assert encoder.texts == 2 and encoder.texts_here() == 2

    named = Note("h:s:0", "h", "s", 0, "Ana", "Ana: hello", "2024-01-01T00:00:00")
    bare = Note("h:s:1", "h", "s", 1, "user", "hello", "2024-01-01T00:00:00")
    assert turn_text(named) == "Ana: hello" and turn_text(bare) == "user: hello"
