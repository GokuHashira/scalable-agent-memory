"""Incremental maintenance: incremental state equals a rebuild, refresh policies set stale flags and defer work
as specified, updates are versioned not deleted, and budgets and determinism hold on the update path."""

import json

import numpy as np
import pytest

from mem27.data.synth import SynthConfig, generate
from mem27.retrieval import stream
from mem27.retrieval.dense import DenseRetriever
from mem27.retrieval.encoder import StubEncoder
from mem27.retrieval.incremental import IncrementalBM25, VectorIndex
from mem27.retrieval.links import build_links
from mem27.retrieval.maintained import MaintainedMemory, RefreshPolicy
from mem27.schema import Note, RetrievalRequest, read_jsonl

PLANS = ("bm25", "dense", "hybrid", "summary_first", "one_hop", "bounded")
BASE, STREAM = 68, 42  # fixture histories hold 110 notes; the stream starts on a turn note


@pytest.fixture(scope="module")
def history(notes_by_history):
    """One fixture history, in time order, split into a base corpus and an update stream."""
    members = max(notes_by_history.values(), key=len)
    ordered = sorted(members, key=lambda n: (n.ts, n.session_id, n.turn_idx))[: BASE + STREAM]
    return ordered[:BASE], ordered[BASE:]


@pytest.fixture(scope="module")
def queries(history):
    base, stream = history
    return [" ".join(n.text.split()[:8]) for n in (base[3], base[40], stream[5], stream[-1])]


def make(encoder, config, plan, policy="R0", **kwargs) -> MaintainedMemory:
    return MaintainedMemory(encoder, config, plan=plan, policy=RefreshPolicy.named(policy, batch_size=16), **kwargs)


def turns_of(notes: list[Note]) -> list[Note]:
    return [n for n in notes if not n.is_session_parent]


def links_of(memory: MaintainedMemory) -> dict:
    return {
        nid: [(lk.type, lk.target_note_id, round(lk.weight, 5)) for lk in memory.neighbours(nid)]
        for nid in sorted(memory._notes)
    }


def bundle_key(bundle) -> tuple:
    return bundle.note_ids, [round(s, 6) for s in bundle.scores], bundle.total_tokens


def test_incremental_bm25_matches_bulk_and_removal_restores_scores():
    docs = ["red apple pie", "green apple", "blue sky over the red barn", "apple apple apple"]
    one_by_one, bulk = IncrementalBM25(), IncrementalBM25()
    for doc in docs[:2]:
        one_by_one.add(doc)
    first = one_by_one.scores("red apple").copy()
    for doc in docs[2:]:
        one_by_one.add(doc)
    for doc in docs:
        bulk.add(doc)
    assert np.array_equal(one_by_one.scores("red apple"), bulk.scores("red apple"))
    assert not np.array_equal(first, one_by_one.scores("red apple")[:2])  # statistics moved with the inserts

    removable = IncrementalBM25(removable=True)
    for doc in docs[:2]:
        removable.add(doc)
    before = removable.scores("red apple").copy()
    extra = removable.add("red red red apple")
    removable.remove(extra)
    after = removable.scores("red apple")
    assert np.array_equal(after[:2], before) and after[extra] == 0.0


def test_vector_index_hnsw_serves_uncommitted_rows_exactly():
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((300, 32)).astype(np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    index = VectorIndex("hnsw")
    index.add(emb[:200])
    index.commit()
    index.add(emb[200:])
    assert index.pending == 100
    hits = dict(index.search(emb[250], 5))
    assert 250 in hits  # a stored-but-unlinked row is still found
    assert index.commit() == 100 and index.pending == 0 and index.since_rebuild == 100
    index.rebuild()
    assert index.since_rebuild == 0 and 250 in dict(index.search(emb[250], 5))


@pytest.mark.parametrize("plan", PLANS)
def test_eager_incremental_equals_rebuild(plan, history, queries, encoder, config):
    base, stream = history
    memory = make(encoder, config, plan)
    memory.build(base)
    for note in stream:
        trace = memory.insert(note)
        assert set(trace) >= {"embed_ms", "bm25_ms", "ann_ms", "summary_ms", "summary_tokens", "links_ms"}
    scratch = make(encoder, config, plan)
    scratch.build([*base, *stream])
    assert links_of(memory) == links_of(scratch)
    assert {k: s.text for k, s in memory._summaries.items()} == {k: s.text for k, s in scratch._summaries.items()}
    for query in queries:
        req = RetrievalRequest(query=query)
        assert bundle_key(memory.retrieve(req)) == bundle_key(scratch.retrieve(req))
    before = [bundle_key(memory.retrieve(RetrievalRequest(query=q))) for q in queries]
    memory.rebuild()
    assert links_of(memory) == links_of(scratch)
    assert before == [bundle_key(memory.retrieve(RetrievalRequest(query=q))) for q in queries]


@pytest.mark.parametrize("policy", ["R1", "R2", "adaptive"])
@pytest.mark.parametrize("plan", ["summary_first", "bounded"])
def test_deferred_policies_converge_to_eager_after_flush(plan, policy, history, queries, encoder, config):
    base, stream = history
    eager, deferred = make(encoder, config, plan), make(encoder, config, plan, policy)
    eager.build(base)
    deferred.build(base)
    eager_work = deferred_work = 0.0
    for i, note in enumerate(stream):
        eager_work += sum(v for k, v in eager.insert(note).items() if k in ("summary_ms", "links_ms"))
        deferred_work += sum(v for k, v in deferred.insert(note).items() if k in ("summary_ms", "links_ms"))
        if i % 20 == 10:
            deferred.retrieve(RetrievalRequest(query=queries[2]))  # lazy work is done when a query touches it
    assert deferred_work >= 0.0 and eager_work > 0.0
    deferred.flush()
    assert deferred.stats()["stale_summaries"] == 0 and deferred.stats()["pending_links"] == 0
    assert links_of(deferred) == links_of(eager)
    for query in queries:
        req = RetrievalRequest(query=query)
        assert bundle_key(deferred.retrieve(req)) == bundle_key(eager.retrieve(req))


def test_summary_stale_flags_under_each_policy(history, encoder, config):
    base, stream = history
    note = stream[0]
    for policy, stale_after_insert in (("R0", False), ("R1", True), ("R2", True)):
        memory = make(encoder, config, "summary_first", policy)
        memory.build([*base, *stream[1:5]])
        trace = memory.insert(note)
        summary = memory.summary(note.history_id, note.session_id)
        key = f"{note.history_id}:{note.session_id}"
        assert (key in memory._stale_summaries) is stale_after_insert, policy
        if summary is not None:
            assert summary.stale is stale_after_insert, policy
        assert (trace["summary_tokens"] > 0) is (not stale_after_insert), policy
    # R1: a query that reaches the session pays for the refresh and clears the flag.
    bundle = memory_r1_query(encoder, config, base, stream)
    assert bundle.trace["refresh"]["summary_tokens"] > 0 and bundle.latency_ms["stages"]["refresh"] > 0


def memory_r1_query(encoder, config, base, stream):
    memory = make(encoder, config, "summary_first", "R1")
    memory.build(base)
    note = stream[0]
    memory.insert(note)
    bundle = memory.retrieve(RetrievalRequest(query=note.text, question_id="q"))
    assert not memory._stale_summaries and memory.query_refresh[0]["question_id"] == "q"
    return bundle


def test_batched_policy_flushes_on_the_batch_boundary(history, encoder, config):
    base, stream = history
    memory = make(encoder, config, "bounded", "R2")  # batch_size 16
    memory.build(base)
    traces = [memory.insert(note) for note in turns_of(stream)[:16]]
    assert all(t["links_ms"] == 0.0 for t in traces[:15]) and traces[15]["links_ms"] > 0.0
    assert memory.stats()["pending_links"] == 0


def test_adaptive_keeps_read_sessions_fresh(history, encoder, config):
    base, stream = history
    memory = make(encoder, config, "summary_first", "adaptive")
    memory.build(base)
    first, second = stream[0], next(n for n in stream[1:] if n.session_id == stream[0].session_id)
    assert memory.insert(first)["summary_tokens"] == 0  # never read: deferred
    memory.retrieve(RetrievalRequest(query=first.text))  # read once: the session is now as read as written
    memory.retrieve(RetrievalRequest(query=first.text))
    assert memory.insert(second)["summary_tokens"] > 0  # hot session: refreshed eagerly


def test_semantic_links_match_the_frozen_link_builder(history, encoder, config):
    base, stream = history
    everything = [*base, *stream]
    memory = make(encoder, config, "bounded")
    memory.build(everything)
    dense = DenseRetriever(encoder)
    dense.build(everything, None)
    frozen = build_links(everything, dense, config["links"]["semantic_k"])
    agree = total = 0
    for note in everything:
        mine = {(lk.type, lk.target_note_id) for lk in memory.neighbours(note.note_id)}
        theirs = {(lk.type, lk.target_note_id) for lk in frozen.neighbours(note.note_id)}
        structural = {e for e in theirs if e[0] != "semantic"}
        assert structural == {e for e in mine if e[0] != "semantic"}, note.note_id
        agree += len(mine & theirs)
        total += len(theirs)
    assert agree / total > 0.98  # semantic ties may break differently between FAISS and the exact scan


def versioned(note: Note, text: str, ts: str) -> Note:
    return Note(
        note_id=f"{note.history_id}:{note.session_id}:{note.turn_idx + 9000}",
        history_id=note.history_id,
        session_id=note.session_id,
        turn_idx=note.turn_idx + 9000,
        role=note.role,
        text=text,
        ts=ts,
        version=2,
    )


def test_apply_update_versions_and_stale_flags(history, encoder, config):
    base, _ = history
    old = base[10]
    later = "2099-01-01T00:00:00"
    new = versioned(old, old.text + " corrected zzzunique", later)
    update = {"update_id": "u1", "ts": later, "op": "correct", "explicit": True, "supersedes_note_id": old.note_id}

    def store(version_policy):
        memory = make(encoder, config, "bm25", version_policy=version_policy)
        memory.build([Note.from_dict(n.__dict__ | {"links": []}) for n in base])
        memory.apply_update(update | {"note": new.__dict__ | {"links": []}})
        return memory

    flagged = store("flag")
    assert flagged.note(old.note_id).valid_to == later and len(flagged) == len(turns_of(base)) + 1  # nothing deleted
    assert ("version", old.note_id) in {(lk.type, lk.target_note_id) for lk in flagged.neighbours(new.note_id)}
    assert flagged.latest_version(old.note_id) == new.note_id

    bundle = flagged.retrieve(RetrievalRequest(query=old.text))
    stale = dict(zip(bundle.note_ids, bundle.stale_flags, strict=True))
    assert stale[old.note_id] is True and stale[new.note_id] is False

    past = flagged.retrieve(RetrievalRequest(query=old.text, as_of_time=old.ts))
    assert new.note_id not in past.note_ids  # the correction does not exist yet at as_of_time
    assert dict(zip(past.note_ids, past.stale_flags, strict=True))[old.note_id] is False
    assert all(flagged.note(nid).ts <= old.ts for nid in past.note_ids)

    assert old.note_id not in store("hide").retrieve(RetrievalRequest(query=old.text)).note_ids

    probe = " ".join(old.text.split()[:6])
    chased = store("chase").retrieve(RetrievalRequest(query=probe, max_results=20)).note_ids
    assert chased.index(new.note_id) < chased.index(old.note_id)  # the latest version is served above the stale one

    with pytest.raises(ValueError, match="supersedes missing note"):
        flagged.apply_update(update | {"supersedes_note_id": "nope", "note": versioned(base[11], "x", later).__dict__})
    with pytest.raises(ValueError, match="already exists"):
        flagged.insert(new)


def test_base_corpus_supersession_closes_the_old_note(history, encoder, config):
    """A supersession pointer inside the base corpus must close the old note exactly as a streamed update does."""
    base, _ = history
    old = base[10]
    new = versioned(old, old.text + " corrected zzzunique", "2099-01-01T00:00:00")
    new.supersedes_note_id = old.note_id
    memory = make(encoder, config, "bm25", version_policy="hide")
    memory.build([Note.from_dict(n.__dict__ | {"links": []}) for n in [*base, new]])
    assert memory.note(old.note_id).valid_to == new.ts
    assert memory.is_stale(old.note_id) and not memory.is_stale(old.note_id, as_of=old.ts)
    bundle = memory.retrieve(RetrievalRequest(query=old.text))
    assert new.note_id in bundle.note_ids and old.note_id not in bundle.note_ids
    past = memory.retrieve(RetrievalRequest(query=old.text, as_of_time=old.ts))
    assert old.note_id in past.note_ids  # still the valid version at that time


def test_traces_count_embedded_texts_and_refreshed_links(history, encoder, config):
    base, stream_notes = history
    note = turns_of(stream_notes)[0]
    for plan, policy, texts, links in (
        ("hybrid", "R0", 1, 0),
        ("summary_first", "R0", 2, 0),  # the note and its re-embedded session summary
        ("summary_first", "R1", 1, 0),
        ("bounded", "R0", 1, 1),
        ("bounded", "R1", 1, 0),
    ):
        memory = make(encoder, config, plan, policy)
        memory.build(base)
        trace = memory.insert(note)
        assert (trace["embedded_texts"], trace["links_refreshed"]) == (texts, links), (plan, policy)
        assert memory.build_work["embedded_texts"] >= len(turns_of(base))


@pytest.mark.parametrize("plan", PLANS)
def test_budget_and_determinism_on_the_update_path(plan, history, queries, encoder, config):
    base, stream = history
    runs = []
    for _ in range(2):
        memory = make(encoder, config, plan, "R1")
        memory.build(base)
        out = []
        for i, note in enumerate(stream):
            memory.insert(note)
            if i % 15 == 0:
                bundle = memory.retrieve(RetrievalRequest(query=queries[i % len(queries)], budget_tokens=300))
                assert bundle.total_tokens <= 300 and len(bundle.note_ids) <= 20
                assert bundle.trace["ranked_ids"][: len(bundle.note_ids)] == bundle.note_ids
                out.append(bundle_key(bundle))
        runs.append(out)
    assert runs[0] == runs[1]


def test_hnsw_store_rebuilds_on_schedule_and_reports_index_health(history, encoder, config):
    base, stream = history
    memory = make(encoder, config, "dense", ann="hnsw", rebuild_every=25)
    memory.build(base)
    for note in stream:
        memory.insert(note)
    assert memory.ann_rebuilds == len(turns_of(stream)) // 25
    health = memory.index_health(n_probes=50, k=5)
    assert health["n_live"] == len(turns_of([*base, *stream])) and 0.9 <= health["recall@5"] <= 1.0
    exact = make(encoder, config, "dense")
    exact.build([*base, *stream])
    req = RetrievalRequest(query=stream[3].text)
    assert memory.retrieve(req).note_ids[0] == exact.retrieve(req).note_ids[0]


def test_misuse_fails_with_actionable_errors(encoder, config):
    with pytest.raises(ValueError, match="pass an encoder"):
        MaintainedMemory(None, config, plan="hybrid")
    with pytest.raises(ValueError, match="unknown refresh policy"):
        RefreshPolicy.named("R9")
    with pytest.raises(RuntimeError, match="call build"):
        MaintainedMemory(encoder, config).retrieve(RetrievalRequest(query="x"))


@pytest.fixture(scope="module")
def tiny_stream(tmp_path_factory):
    """A generated 600-note world: base corpus, update stream and 40 questions spread over the stream."""
    root = tmp_path_factory.mktemp("stream")
    generate(SynthConfig(name="t600", n_notes=600, n_questions=12, n_stream_questions=40), root)
    return root / "t600"


def ranked(run_dir):
    return [(b["question_id"], b["note_ids"]) for b in read_jsonl(run_dir / "bundles.jsonl")]


def test_stream_run_reuses_embeddings_and_records_where_they_came_from(tiny_stream, encoder, config, tmp_path):
    path = tmp_path / "emb.npz"
    first = stream.run_one(
        encoder, config, tiny_stream, tmp_path / "live", plan="summary_first", cache=stream.open_cache(path, encoder)
    )
    emb = first["embedding"]
    assert emb["updates_live"] == first["n_updates"] > 0 and emb["updates_cached"] == 0
    assert emb["base_notes_live"] == first["n_base_notes"] and emb["live_ms_per_update_note"] > 0
    assert first["per_update"]["embedded_texts"] == 2.0  # eager: each update embeds the note and its summary
    assert first["components"] == ["summary"] and path.exists()

    second = stream.run_one(
        encoder, config, tiny_stream, tmp_path / "cached", plan="summary_first", cache=stream.open_cache(path, encoder)
    )
    emb = second["embedding"]
    assert emb["updates_cached"] == second["n_updates"] and emb["base_notes_precomputed"] == second["n_base_notes"]
    assert emb["cached_ms_charged_per_note"] == pytest.approx(first["embedding"]["live_ms_per_update_note"])
    assert emb["per_note_cost_measured_on"] == "live" and emb["base_batch_embed_ms_live"] > 0
    assert second["per_update"]["embed_ms"] == pytest.approx(first["embedding"]["live_ms_per_update_note"])
    assert ranked(tmp_path / "cached") == ranked(tmp_path / "live")  # cached embeddings change no ranking
    saved = json.loads((tmp_path / "cached" / "maintenance.json").read_text())
    assert saved["embedding"]["cache_path"] == str(path)

    class OtherEncoder(StubEncoder):
        name = "other-encoder"

    with pytest.raises(ValueError, match="holds embeddings of encoder"):
        stream.open_cache(path, OtherEncoder())


def test_limit_updates_asks_only_questions_dated_before_the_cut(tiny_stream, config, tmp_path):
    updates = list(read_jsonl(tiny_stream / "updates.jsonl"))
    limit = len(updates) // 3
    report = stream.run_one(None, config, tiny_stream, tmp_path / "cut", plan="bm25", limit_updates=limit)
    assert report["n_updates"] == limit and report["limit_updates"] == limit
    assert 0 < report["n_questions"] < 40 and report["n_questions"] + report["n_questions_after_cut"] == 40
    dates = {q["question_id"]: q["question_date"] for q in read_jsonl(tiny_stream / "questions_stream.jsonl")}
    asked = [qid for qid, _ in ranked(tmp_path / "cut")]
    assert all(dates[qid] < updates[limit]["ts"] for qid in asked)
    full = stream.run_one(None, config, tiny_stream, tmp_path / "full", plan="bm25")
    assert full["n_questions"] == 40 and full["n_questions_after_cut"] == 0 and full["n_updates"] == len(updates)
    assert ranked(tmp_path / "full")[: len(asked)] == ranked(tmp_path / "cut")  # the cut changes nothing before it


@pytest.mark.parametrize("plan", ["summary_first", "bounded"])
def test_deferred_stream_does_less_work_and_flushes_to_the_eager_state(plan, tiny_stream, encoder, config, tmp_path):
    reports = {
        policy: stream.run_one(encoder, config, tiny_stream, tmp_path / policy, plan=plan, policy=policy)
        for policy in ("R0", "R1")
    }
    count = "embedded_texts" if plan == "summary_first" else "links_refreshed"
    eager, lazy = reports["R0"], reports["R1"]
    assert sum(eager["outstanding_at_end"][name] for name in ("summary_ms", "links_ms")) == 0.0
    assert lazy["per_update"][count] < eager["per_update"][count]  # work really was deferred
    assert lazy["per_update"][count] <= lazy["per_update_incl_outstanding"][count] <= eager["per_update"][count]
    assert lazy["retrieval_latency_ms"]["total"] >= lazy["retrieval_latency_ms_excl_refresh"]["total"]
