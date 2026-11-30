"""The A-Mem adapter against the fake OpenAI-compatible endpoint, for both of the authors' code bases."""

import json

import pytest

from mem27.baselines.common import FakeOpenAIServer

TURNS = 6


def _toy_dataset(tmp_path):
    data = tmp_path / "data" / "toy"
    data.mkdir(parents=True)
    notes = [
        {
            "note_id": f"h1:s00:{t}",
            "history_id": "h1",
            "session_id": "s00",
            "turn_idx": t,
            "role": "Ana" if t % 2 == 0 else "Ben",
            "text": f"{'Ana' if t % 2 == 0 else 'Ben'}: fact number {t} about project{t}",
            "ts": "2024-01-01T10:00:00",
            "metadata": {"date_raw": "10:00 am on 1 January, 2024"},
        }
        for t in range(TURNS)
    ]
    question = {
        "question_id": "h1_q0", "history_id": "h1", "question_type": "single-hop", "question": "What about project3?",
        "question_date": "2024-02-01T00:00:00", "answer": "x", "gold_session_ids": [], "gold_note_ids": [],
        "split": "test",
    }  # fmt: skip
    (data / "notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    (data / "questions.jsonl").write_text(json.dumps(question) + "\n")
    return data, notes


def _run(tmp_path, responder, *extra):
    from mem27.baselines.amem_frozen import main

    data, notes = _toy_dataset(tmp_path)
    out = tmp_path / "runs" / "amem-toy"
    seen = []

    def recording(messages):
        seen.append(messages)
        return responder(messages)

    with FakeOpenAIServer(recording, model="fake-writer") as server:
        report = main(
            ["--dataset", str(data), "--out", str(out), "--base-url", server.url, "--encoder", "stub",
             "--concurrency", "1", *extra]
        )  # fmt: skip
        requests = server.requests
    bundle = json.loads((out / "bundles.jsonl").read_text().splitlines()[0])
    assert json.loads((out / "maintenance.json").read_text())["total"] == report["total"]
    return report, bundle, notes, requests, seen


def _check_bundle(bundle, notes):
    from mem27.baselines.amem_frozen import MEMORY_MARK

    assert bundle["plan"] == "amem" and bundle["note_ids"] and len(bundle["note_ids"]) == len(bundle["passages"])
    assert len(set(bundle["note_ids"])) == len(bundle["note_ids"])
    assert set(bundle["note_ids"]) <= {n["note_id"] for n in notes}  # every note is traced to its source turn
    assert all(p.startswith(MEMORY_MARK + "[10:00 am on 1 January, 2024] ") for p in bundle["passages"])
    assert "project3" in bundle["passages"][0]  # the stub encoder ranks the turn that shares the question's word


def _paper():
    pytest.importorskip("litellm", reason="A-Mem lives in its own environment")
    from mem27.baselines.amem_frozen import fake_writer, load_amem

    try:
        load_amem("paper")
    except ImportError as exc:
        pytest.skip(str(exc))
    return fake_writer


def test_amem_paper_code_against_a_fake_endpoint(tmp_path):
    report, bundle, notes, requests, seen = _run(tmp_path, _paper(), "--impl", "paper")
    total = report["total"]
    assert requests == 2 * TURNS  # note construction and evolution for every turn
    assert total["llm_calls"] == 2 * TURNS and total["analysis_calls"] == TURNS and total["evolution_calls"] == TURNS
    assert total["llm_prompt_tokens"] > 0 and total["llm_completion_tokens"] > 0
    assert total["embedded_texts"] == 2 * TURNS - 1  # each note as stored, plus as a neighbour query after the first
    assert total["notes_stored"] == TURNS and total["failed_adds"] == 0
    assert total["llm_errors"] == 0 and total["unusable_replies"] == 0
    assert total["links_added"] == TURNS - 1 and total["evolutions"] == TURNS - 1 and total["neighbor_updates"] > 0
    assert report["per_turn"]["llm_calls_per_turn"] == 2.0 and report["amem"]["commit"]
    assert seen[0][0]["content"] == "You must respond with a JSON object."  # A-Mem's own request, unchanged
    assert "[10:00 am on 1 January, 2024] Ana: fact number 0 about project0" in seen[0][1]["content"]
    _check_bundle(bundle, notes)
    assert "context: " in bundle["passages"][0] and "keywords: " in bundle["passages"][0]
    assert bundle["trace"]["linked"] > 0  # linked notes are followed at retrieval


def test_amem_failures_are_counted_not_dropped(tmp_path):
    _paper()
    report, bundle, notes, requests, _ = _run(tmp_path, lambda messages: "this is not JSON", "--impl", "paper")
    total = report["total"]
    assert requests == 2 * TURNS and total["unusable_replies"] == 2 * TURNS
    assert total["notes_stored"] == TURNS and total["links_added"] == 0 and total["evolutions"] == 0
    assert report["amem_absorbed_failures"]  # the paper code's own tally agrees that something went wrong
    _check_bundle(bundle, notes)


def test_amem_library_against_a_fake_endpoint(tmp_path):
    pytest.importorskip("agentic_memory", reason="A-Mem lives in its own environment")
    from mem27.baselines.amem_frozen import fake_writer

    report, bundle, notes, requests, _ = _run(tmp_path, fake_writer, "--impl", "library")
    total = report["total"]
    assert requests == TURNS - 1  # as shipped: one evolution call per turn once there is a neighbour, no analysis
    assert total["llm_calls"] == TURNS - 1 and total["analysis_calls"] == 0 and total["llm_prompt_tokens"] > 0
    assert total["embedded_texts"] == 2 * TURNS - 1 and total["notes_stored"] == TURNS and total["failed_adds"] == 0
    assert total["links_added"] == TURNS - 1 and report["vector_store"].startswith("chromadb")
    _check_bundle(bundle, notes)


def test_amem_library_with_note_construction(tmp_path):
    pytest.importorskip("agentic_memory", reason="A-Mem lives in its own environment")
    from mem27.baselines.amem_frozen import fake_writer

    report, bundle, notes, requests, _ = _run(tmp_path, fake_writer, "--impl", "library", "--note-construction")
    assert requests == 2 * TURNS - 1 and report["total"]["analysis_calls"] == TURNS
    _check_bundle(bundle, notes)
    assert "keywords: " in bundle["passages"][0]
