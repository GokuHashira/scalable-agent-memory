"""The Graphiti adapter against the fake OpenAI-compatible endpoint, with the real graph database (Relate).

`graphiti_responder` answers each of Graphiti's prompts with JSON that matches that prompt's response model
(ExtractedEntities, NodeResolutions, ExtractedEdges, EdgeDuplicate, SummarizedEntities, ...), built from the
prompt itself, so the whole ingestion pipeline runs. scripts/slurm/test_graphiti_cpu.sh reuses it.
"""

import json
import re

import pytest

TURNS = 6


def _block(text, tag):
    """The content between <TAG> and </TAG>, parsed as JSON when it is JSON."""
    found = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", text, re.S)
    if not found:
        return None
    try:
        return json.loads(found.group(1))
    except ValueError:
        return found.group(1)


def _names(items):
    if not isinstance(items, list):
        return []
    return [str(i.get("name")) for i in items if isinstance(i, dict) and i.get("name")]


def _speaker_and_words(message):
    message = message if isinstance(message, str) else json.dumps(message)
    speaker, _, said = message.partition(":")
    words = [w for w in re.findall(r"\b[A-Z][a-z]{3,}\b", said) if w != speaker.strip()]
    return speaker.strip(), list(dict.fromkeys(words))[:2]


def graphiti_responder(messages):
    """Schema-valid JSON for every Graphiti prompt used while adding message episodes."""
    user = messages[-1]["content"]
    system = messages[0]["content"] if messages else ""
    if "<NEW FACT>" in user:  # dedupe_edges.resolve_edge -> EdgeDuplicate
        return json.dumps({"duplicate_facts": [], "contradicted_facts": []})
    if "<FACTS>" in user:  # extract_edges.extract_timestamps_batch -> BatchEdgeTimestamps
        facts = _block(user, "FACTS")
        count = len(facts) if isinstance(facts, list) else 1
        return json.dumps({"timestamps": [{"valid_at": None, "invalid_at": None}] * count})
    if "<EXISTING ENTITIES>" in user:  # dedupe_nodes.nodes -> NodeResolutions
        names = _names(_block(user, "ENTITIES"))
        resolved = [{"id": i, "name": n, "duplicate_candidate_id": -1} for i, n in enumerate(names)]
        return json.dumps({"entity_resolutions": resolved})
    if "<CURRENT_MESSAGE>" in user:  # extract_edges.edge -> ExtractedEdges
        names = _names(_block(user, "ENTITIES"))
        current = str(_block(user, "CURRENT_MESSAGE") or "")
        edges = [
            {"source_entity_name": names[0], "target_entity_name": other, "relation_type": "TALKED_ABOUT",
             "fact": f"{names[0]} talked about {other}: {current[:80]}", "valid_at": None, "invalid_at": None,
             "episode_indices": [0]}
            for other in names[1:3]
        ]  # fmt: skip
        return json.dumps({"edges": edges})
    if "<CURRENT MESSAGE>" in user and "Speaker" in user:  # extract_nodes.extract_message -> ExtractedEntities
        speaker, words = _speaker_and_words(_block(user, "CURRENT MESSAGE") or "")
        entities = [{"name": n, "entity_type_id": 0, "episode_indices": [0]} for n in [speaker, *words] if n]
        return json.dumps({"extracted_entities": entities})
    if "<ENTITIES>" in user and "summar" in (user + system).lower():  # SummarizedEntities
        names = _names(_block(user, "ENTITIES"))
        return json.dumps({"summaries": [{"name": n, "summary": f"{n} came up in the conversation."} for n in names]})
    # Anything else (should not happen with message episodes): a superset that satisfies the small models.
    return json.dumps({"summary": "nothing new", "description": "nothing new", "summaries": []})


def _toy_dataset(tmp_path, bad_date=False):
    data = tmp_path / "data" / "toy"
    data.mkdir(parents=True)
    people = ["Ana", "Ben"]
    notes = [
        {
            "note_id": f"h1:s01:{t}",
            "history_id": "h1",
            "session_id": "s01",
            "turn_idx": t,
            "role": people[t % 2],
            "text": f"{people[t % 2]}: I visited Paris and Berlin with my friend Carla, story number {t}.",
            "ts": "not a date" if bad_date and t == 3 else "2024-01-01T10:00:00",
            "metadata": {"date_raw": "10:00 am on 1 January, 2024"},
        }
        for t in range(TURNS)
    ]
    questions = [
        {"question_id": f"h1_q{i}", "history_id": "h1", "question_type": "single-hop", "question": q,
         "question_date": "2024-02-01T00:00:00", "answer": "x", "gold_session_ids": [], "gold_note_ids": [],
         "split": "test"}
        for i, q in enumerate(["Who went to Paris?", "Where does Carla live?"])
    ]  # fmt: skip
    (data / "notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    (data / "questions.jsonl").write_text("\n".join(json.dumps(q) for q in questions) + "\n")
    return data, notes


def _run(tmp_path, responder=graphiti_responder, **kwargs):
    pytest.importorskip("graphiti_core")
    pytest.importorskip("relate")
    from mem27.baselines.common import FakeOpenAIServer
    from mem27.baselines.graphiti_frozen import main

    data, notes = _toy_dataset(tmp_path, **kwargs)
    out = tmp_path / "runs" / "graphiti-toy"
    with FakeOpenAIServer(responder, model="fake-writer") as server:
        report = main(["--dataset", str(data), "--out", str(out), "--base-url", server.url, "--encoder", "stub"])
        requests = server.requests
    bundles = [json.loads(line) for line in (out / "bundles.jsonl").read_text().splitlines()]
    return report, bundles, notes, requests, out


def test_ingests_every_turn_and_writes_bundles(tmp_path):
    report, bundles, notes, requests, out = _run(tmp_path)
    total = report["total"]
    assert report["turns"] == TURNS and total["episodes_stored"] == TURNS and total["failed_episodes"] == 0
    assert total["llm_calls"] == requests > 0 and total["llm_prompt_tokens"] > 0
    assert total["unusable_responses"] == 0 and total["embedded_texts"] > 0
    assert total["entities"] > 0 and total["facts_extracted"] > 0
    assert [b["question_id"] for b in bundles] == ["h1_q0", "h1_q1"]
    real = {n["note_id"] for n in notes}
    assert any(b["note_ids"] for b in bundles)
    for bundle in bundles:
        assert set(bundle["note_ids"]) <= real and bundle["total_tokens"] <= 2048
        assert len(bundle["note_ids"]) == len(bundle["passages"]) <= 20
        texts = {n["note_id"]: n["text"] for n in notes}
        for nid, passage, kind in zip(bundle["note_ids"], bundle["passages"], bundle["trace"]["kinds"], strict=True):
            assert passage == texts[nid] if kind == "episode" else passage.startswith("[memory] ")
    assert (out / "partial" / "h1.json").exists() and report["graphiti_core_version"]
    assert not any("_memory_only" in b for b in bundles)
    alt = [json.loads(line) for line in (out / "memory_only" / "bundles.jsonl").read_text().splitlines()]
    assert [b["question_id"] for b in alt] == ["h1_q0", "h1_q1"] and any(b["note_ids"] for b in alt)
    assert all(p.startswith("[memory] ") for b in alt for p in b["passages"])


def test_checkpoint_is_reused(tmp_path):
    _run(tmp_path)
    from mem27.baselines.common import FakeOpenAIServer
    from mem27.baselines.graphiti_frozen import main

    out = tmp_path / "runs" / "graphiti-toy"
    with FakeOpenAIServer(graphiti_responder, model="fake-writer") as server:
        main(["--dataset", str(tmp_path / "data" / "toy"), "--out", str(out), "--base-url", server.url,
              "--encoder", "stub"])  # fmt: skip
        assert server.requests == 0


def test_unusable_writer_is_counted(tmp_path, monkeypatch):
    pytest.importorskip("graphiti_core")
    from graphiti_core.llm_client.client import LLMClient
    from tenacity import wait_none

    monkeypatch.setattr(LLMClient._generate_response_with_retry.retry, "wait", wait_none())  # no back-off in tests
    report, bundles, *_ = _run(tmp_path, responder=lambda messages: '{"cut off')
    total = report["total"]
    assert total["failed_episodes"] == TURNS and total["unusable_responses"] > 0
    assert len(bundles) == 2


def test_bad_date_fails_loudly(tmp_path):
    with pytest.raises(ValueError, match="bad session date"):
        _run(tmp_path, bad_date=True)
