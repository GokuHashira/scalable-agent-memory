"""Hybrid + rerank and hybrid + MMR controls: same candidates as hybrid, reordered; budget and determinism."""

import numpy as np
import pytest

from mem27.retrieval.base import StageTimer
from mem27.retrieval.controls import MMRHybrid, OverlapReranker, RerankedHybrid, mmr_order, run_controls
from mem27.retrieval.indexing import build_indexes
from mem27.retrieval.plans import make_hybrid
from mem27.schema import RetrievalRequest, read_jsonl, write_jsonl


@pytest.fixture(scope="module")
def history(notes_by_history):
    return max(notes_by_history.values(), key=len)


@pytest.fixture(scope="module")
def query(history):
    return " ".join(history[25].text.split()[:8])


def test_mmr_order_trades_relevance_for_diversity():
    vectors = np.array([[1.0, 0.0], [0.999, 0.045], [0.0, 1.0]])  # 0 and 1 are near-duplicates
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    relevance = np.array([0.9, 0.89, 0.5])
    assert [i for i, _ in mmr_order(relevance, vectors, 1.0)] == [0, 1, 2]  # lambda 1 is plain relevance order
    assert [i for i, _ in mmr_order(relevance, vectors, 0.5)] == [0, 2, 1]  # the duplicate is pushed down
    assert mmr_order(np.zeros(0), np.zeros((0, 2)), 0.7) == []


def test_controls_reorder_hybrid_candidates_within_budget(history, query, encoder, config):
    hybrid = make_hybrid(encoder, config)
    hybrid.build(history, None)
    fused, _ = hybrid.fuse(query, StageTimer())
    pool = {nid for nid, _ in fused[:50]}
    request = RetrievalRequest(query=query, budget_tokens=400)
    reranked = RerankedHybrid(hybrid, OverlapReranker(), depth=50)
    diverse = MMRHybrid(hybrid, lam=0.7, depth=50)
    for control in (reranked, diverse):
        control.build(history, None)
        bundle = control.retrieve(request)
        assert bundle.note_ids and set(bundle.note_ids) <= pool  # only hybrid's candidates, reordered
        assert bundle.total_tokens <= 400 and len(bundle.note_ids) <= 20
        assert bundle.note_ids == control.retrieve(request).note_ids  # deterministic
    top = reranked.retrieve(RetrievalRequest(query=query))
    assert top.scores == sorted(top.scores, reverse=True) and top.trace["reranker"] == "stub-overlap"
    assert top.plan == "p2r" and "rerank" in top.latency_ms["stages"]
    relevance_only = MMRHybrid(hybrid, lam=1.0, depth=50)
    relevance_only.build(history, None)
    by_cosine = relevance_only.retrieve(RetrievalRequest(query=query)).note_ids
    cosine = hybrid.dense.similarity(hybrid.dense.query_vector(query), by_cosine)
    assert [cosine[n] for n in by_cosine] == sorted((cosine[n] for n in by_cosine), reverse=True)
    assert diverse.retrieve(RetrievalRequest(query=query)).plan == "p2m"


def test_run_controls_writes_run_directories(tmp_path, notes_by_history, questions, encoder, config):
    wanted = sorted(notes_by_history)[:2]
    data = tmp_path / "data" / "toy"
    write_jsonl(data / "notes.jsonl", [n for h in wanted for n in notes_by_history[h]])
    write_jsonl(data / "questions.jsonl", [q for q in questions if q.history_id in wanted])
    build_indexes(data, data / "index", ["bm25", "dense"], "stub", config)
    out = run_controls(
        data, data / "index", tmp_path / "runs", ["rerank", "mmr"], config, encoder, OverlapReranker(), "stub"
    )
    assert out["rerank"].name == "hybrid_rerank-toy-seed0-warm" and out["mmr"].name == "hybrid_mmr-toy-seed0-warm"
    asked = sum(1 for q in questions if q.history_id in wanted)
    for run_dir in out.values():
        rows = list(read_jsonl(run_dir / "bundles.jsonl"))
        assert len(rows) == asked and all(r["total_tokens"] <= config["budget_tokens"] for r in rows)
        assert (run_dir / "config.resolved.yaml").exists() and (run_dir / "env.json").exists()
