"""Latency protocol (cold, warm, concurrency) on the fixture with the stub encoder and the stub reranker."""

import json

import pytest

from mem27.retrieval import latency
from mem27.retrieval.indexing import build_indexes
from mem27.schema import write_jsonl


@pytest.fixture(scope="module")
def toy(tmp_path_factory, notes_by_history, questions, config):
    wanted = sorted(notes_by_history)[:4]
    data = tmp_path_factory.mktemp("latency") / "toy"
    write_jsonl(data / "notes.jsonl", [n for h in wanted for n in notes_by_history[h]])
    write_jsonl(data / "questions.jsonl", [q for q in questions if q.history_id in wanted])
    build_indexes(data, data / "index", ["bm25", "dense", "summary_first", "links"], "stub", config)
    return data


def test_select_questions_spreads_over_the_file(questions):
    picked = latency.select_questions(questions, 5)
    assert [q.question_id for q in picked] == [questions[i * len(questions) // 5].question_id for i in range(5)]
    assert latency.select_questions(questions, None) == questions
    assert len(latency.select_questions(questions, 10_000)) == len(questions)


def test_group_stages_accounts_for_the_whole_query():
    grouped = latency.group_stages(
        10.0, {"summary_encode_query": 4.0, "bm25": 1.0, "fuse": 0.5, "rerank": 2.0, "pack": 1.5}
    )
    assert grouped == {"embed_query": 4.0, "search": 1.5, "rerank": 2.0, "pack": 1.5, "other": 1.0}
    assert sum(grouped.values()) == pytest.approx(10.0)


def test_across_reports_median_and_quartiles():
    stat = latency.across([3.0, None, 1.0, 2.0])
    assert (stat["median"], stat["q1"], stat["q3"], stat["min"], stat["max"]) == (2.0, 1.5, 2.5, 1.0, 3.0)
    assert latency.across([None]) is None


def test_resident_fraction_is_a_share_or_unknown(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"x" * 20_000)
    got = latency.resident_fraction([path, tmp_path / "empty"]) if (tmp_path / "empty").write_bytes(b"") == 0 else None
    assert got is None or (got["bytes"] == 20_000 and 0.0 <= got["resident_fraction"] <= 1.0)
    assert latency.resident_fraction([tmp_path / "missing"]) is None


class _Flaky:
    """Fails like a contended HF tokenizer on its first two calls."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    def retrieve(self, request):
        self.calls += 1
        if self.calls <= 2:
            raise RuntimeError("Already borrowed")
        return self.inner.retrieve(request)


@pytest.mark.parametrize("clients", [None, 1, 3])
def test_run_pass_times_every_job_once(toy, config, encoder, notes_by_history, clients):
    history = sorted(notes_by_history)[0]
    retriever = latency._load_retriever(
        "hybrid", toy / "index", history, notes_by_history[history], encoder, None, config
    )
    request = latency.RetrievalRequest(query="what is my kalo", question_id="q")
    jobs = [(retriever, request)] * 7
    result = latency.run_pass(jobs, clients=clients)
    assert result["clients"] == (clients or 1) and result["latency_ms"]["n"] == 7 == len(result["raw_stages_ms"])
    assert result["qps"] > 0 and result["tokenizer_retries"] == 0
    assert all(ms > 0 for ms in result["raw_ms"]) and result["wall_s"] * 1000 >= max(result["raw_ms"])
    if clients in (None, 1):  # one client: the pass cannot be shorter than its queries laid end to end
        assert result["wall_s"] * 1000 >= sum(result["raw_ms"]) * 0.999
    flaky = latency.run_pass([(_Flaky(retriever), request)] * 3, clients=clients)
    assert flaky["latency_ms"]["n"] == 3 and flaky["tokenizer_retries"] >= 2


def test_run_pass_surfaces_client_errors(toy, config, encoder, notes_by_history):
    class Broken:
        def retrieve(self, request):
            raise RuntimeError("index not built")

    with pytest.raises(RuntimeError, match="index not built"):
        latency.run_pass([(Broken(), None)] * 4, clients=3)


@pytest.mark.parametrize("name", latency.ALL_PLANS)
def test_measure_one_plan(toy, config, name):
    result = latency.measure(name, toy, toy / "index", config, "stub", "stub", n_questions=3)
    assert result["plan"] == name and result["n_questions"] == 3 and result["n_histories"] == 3
    assert result["cold"]["first_query_ms"] == result["cold"]["raw_ms"][0]
    for part in (result["cold"], result["warm"], result["concurrency"]["1"], result["concurrency"]["3"]):
        assert part["latency_ms"]["n"] == 3 and part["latency_ms"]["p95"] >= part["latency_ms"]["p50"] > 0
        assert set(part["stage_group_p50_ms"]) == set(latency.STAGE_GROUPS)
    assert result["concurrency"]["3"]["clients"] == 3 and result["throughput_ratio"]["value"] > 0
    assert result["process"]["index_load_per_history_ms"]["n"] == 3
    embeds = result["warm"]["stage_group_mean_ms"]["embed_query"] > 0
    assert embeds == (name != "bm25")  # every plan but bm25 embeds the query
    assert (result["warm"]["stage_group_mean_ms"]["rerank"] > 0) == (name in ("hybrid_rerank", "one_hop", "bounded"))
    assert (result["reranker"] == "stub-overlap") == (name == "hybrid_rerank")
    assert "encoder_load_ms" in result["process"] or name == "bm25"


def test_cli_writes_report_in_process(toy, tmp_path):
    out = tmp_path / "latency-toy"
    argv = [
        "--dataset", str(toy), "--encoder", "stub", "--reranker", "stub", "--n-questions", "4",
        "--repetitions", "2", "--plans", "bm25", "hybrid", "hybrid_rerank", "--out", str(out), "--in-process",
        "--exclusive-note", "shared node (test)",
    ]  # fmt: skip
    assert latency.main(argv) == out
    report = json.loads((out / "latency.json").read_text())
    assert report["meta"]["failures"] == [] and report["meta"]["repetitions"] == 2
    assert set(report["summary"]) == {"bm25", "hybrid", "hybrid_rerank"}
    stat = report["summary"]["hybrid"]["warm_p50_ms"]
    assert len(stat["values"]) == 2 and stat["q1"] <= stat["median"] <= stat["q3"]
    assert report["summary"]["bm25"]["encoder_load_ms"] is None
    assert len(report["repetitions"]["hybrid"]) == 2 and report["env"]["libs"]["numpy"]
    assert sorted(p.name for p in (out / "raw").iterdir())[0] == "bm25-rep0.json"
    text = (out / "latency.md").read_text()
    assert "| hybrid_rerank |" in text and "c=3 q/s" in text and "shared node (test)" in text


def test_worker_subprocess_round_trip(toy, tmp_path):
    out = tmp_path / "latency-sub"
    argv = [
        "--dataset", str(toy), "--encoder", "stub", "--n-questions", "2", "--repetitions", "1",
        "--plans", "bm25", "--out", str(out),
    ]  # fmt: skip
    latency.main(argv)
    report = json.loads((out / "latency.json").read_text())
    assert report["meta"]["isolation"].startswith("one fresh process")
    assert report["summary"]["bm25"]["process_wall_s"]["median"] > 0
