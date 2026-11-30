"""Cost-counting client wrapper and the fake OpenAI-compatible endpoint used to test memory-system adapters."""

import json

import pytest

from mem27.baselines.common import CostLLM, CountingClient, FakeOpenAIServer, Usage


def test_counting_client_counts_calls_tokens_and_applies_model_settings():
    openai = pytest.importorskip("openai")
    seen = []

    def responder(messages):
        seen.append(messages)
        return "four words in reply"

    with FakeOpenAIServer(responder, model="Qwen/Qwen3-8B") as server:
        usage = Usage()
        raw = openai.OpenAI(base_url=server.url, api_key="EMPTY")
        client = CountingClient(raw, usage, "Qwen/Qwen3-8B")
        reply = client.chat.completions.create(
            model="Qwen/Qwen3-8B", messages=[{"role": "user", "content": "one two three"}], max_tokens=16
        )
        assert reply.choices[0].message.content == "four words in reply"
        assert client.models.list().data[0].id == "Qwen/Qwen3-8B"  # everything else is delegated
        counts = usage.snapshot()
        assert counts["llm_calls"] == 1 and counts["llm_prompt_tokens"] == 3 and counts["llm_completion_tokens"] == 4
        assert server.requests == 1 and seen[0][0]["content"] == "one two three"

        llm = CostLLM(server.url)  # the same endpoint through the client the All-Mem adapter uses
        assert llm.model == "Qwen/Qwen3-8B" and llm.chat("system", "user text", 8) == "four words in reply"
        assert llm.usage.snapshot()["llm_prompt_tokens"] == 3  # "system" + "user text"


def test_mem0_adapter_against_a_fake_endpoint(tmp_path):
    pytest.importorskip("mem0", reason="mem0ai lives in the separate memory-system environment")
    from mem27.baselines.mem0_frozen import MEMORY_MARK, main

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
        for t in range(6)
    ]
    question = {
        "question_id": "h1_q0", "history_id": "h1", "question_type": "single-hop", "question": "What about project3?",
        "question_date": "2024-02-01T00:00:00", "answer": "x", "gold_session_ids": [], "gold_note_ids": [],
        "split": "test",
    }  # fmt: skip
    (data / "notes.jsonl").write_text("\n".join(json.dumps(n) for n in notes) + "\n")
    (data / "questions.jsonl").write_text(json.dumps(question) + "\n")

    def responder(messages):
        return json.dumps({"memory": [{"text": messages[-1]["content"].strip().splitlines()[-1][-80:]}]})

    with FakeOpenAIServer(responder, model="fake-writer") as server:
        report = main(
            ["--dataset", str(data), "--out", str(tmp_path / "runs" / "mem0-toy"), "--base-url", server.url,
             "--encoder", "stub", "--concurrency", "1"]
        )  # fmt: skip
        assert server.requests == 6  # one extraction call per ingested turn
    assert report["total"]["llm_calls"] == 6 and report["total"]["failed_adds"] == 0
    assert report["per_turn"]["embedded_texts_per_turn"] >= 1.0 and report["vector_store"] == "qdrant"
    bundle = json.loads((tmp_path / "runs" / "mem0-toy" / "bundles.jsonl").read_text().splitlines()[0])
    assert bundle["plan"] == "mem0" and bundle["note_ids"] and len(bundle["note_ids"]) == len(bundle["passages"])
    assert all(p.startswith(MEMORY_MARK) for p in bundle["passages"])
    assert set(bundle["note_ids"]) <= {n["note_id"] for n in notes}  # every memory is traced to a source turn
