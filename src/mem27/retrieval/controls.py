"""Strong non-learned controls on top of hybrid retrieval: a cross-encoder reranker and MMR diversification.

Both take the hybrid plan's fused candidates (reciprocal-rank fusion of BM25 and dense, top `depth`) and only
reorder them, so they see exactly the candidates hybrid sees and run under the same token and result budget.

  hybrid_rerank  score each (question, turn) pair with a cross-encoder and sort by that score
  hybrid_mmr     greedy maximal marginal relevance: next = argmax λ·cos(q, d) − (1 − λ)·max cos(d, selected)

They are controls for the planner comparison (research plan: a planner must beat hybrid + rerank and
hybrid + MMR, not only plain hybrid) and are kept out of the frozen plan registry (`plans.py`).

  python scripts/run_controls.py --dataset data/locomo        # after build_indexes / run_dataset for that dataset
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml

from mem27.retrieval.base import BaseRetriever, SearchResult, StageTimer, rank
from mem27.retrieval.bm25 import tokenize
from mem27.retrieval.encoder import Encoder, make_encoder
from mem27.retrieval.hybrid import HybridRetriever
from mem27.retrieval.indexing import group_by_history
from mem27.retrieval.plans import load_plan
from mem27.retrieval.profiling import capture_env
from mem27.retrieval.runner import _request
from mem27.schema import Note, RetrievalRequest, Summary, load_notes, load_questions, to_dict, write_jsonl

CONTROL_NAMES = {"rerank": "hybrid_rerank", "mmr": "hybrid_mmr"}
CONTROL_IDS = {"rerank": "p2r", "mmr": "p2m"}


class Reranker(Protocol):
    name: str

    def score(self, query: str, passages: list[str]) -> np.ndarray: ...


class OverlapReranker:
    """Deterministic stand-in for tests: share of query tokens that occur in the passage."""

    name = "stub-overlap"

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        terms = set(tokenize(query))
        if not terms:
            return np.zeros(len(passages))
        return np.array([len(terms & set(tokenize(p))) / len(terms) for p in passages])


class CrossEncoderReranker:
    """A sentence-transformers cross-encoder; passages longer than `max_length` tokens are truncated by it."""

    def __init__(self, model: str, max_length: int = 512, batch_size: int = 64):
        from sentence_transformers import CrossEncoder

        self.name = model
        self.batch_size = batch_size
        self._model = CrossEncoder(model, max_length=max_length)

    def score(self, query: str, passages: list[str]) -> np.ndarray:
        if not passages:
            return np.zeros(0)
        scores = self._model.predict([(query, p) for p in passages], batch_size=self.batch_size)
        return np.asarray(scores, dtype=np.float64)


def make_reranker(kind: str, config: dict[str, Any]) -> Reranker:
    if kind == "stub":
        return OverlapReranker()
    if kind == "model":
        cfg = config["controls"]["rerank"]
        return CrossEncoderReranker(cfg["model"], max_length=cfg["max_length"])
    raise ValueError(f"unknown reranker kind {kind!r}; expected 'model' or 'stub'")


class _HybridControl(BaseRetriever):
    """Shared plumbing: wraps a hybrid retriever and exposes its top-`depth` fused candidates."""

    def __init__(self, hybrid: HybridRetriever, depth: int):
        super().__init__()
        self.hybrid, self.depth = hybrid, depth

    def _build_index(self, notes: list[Note], summaries: list[Summary] | None) -> None:
        if not self.hybrid.is_built:
            self.hybrid.build(notes, summaries)

    def _candidates(self, query: str, timer: StageTimer) -> tuple[list[str], np.ndarray]:
        fused, qvec = self.hybrid.fuse(query, timer)
        return [nid for nid, _ in fused[: self.depth]], qvec


class RerankedHybrid(_HybridControl):
    plan_id = "p2r"

    def __init__(self, hybrid: HybridRetriever, reranker: Reranker, depth: int = 50):
        super().__init__(hybrid, depth)
        self.reranker = reranker

    def _search(self, req: RetrievalRequest, timer: StageTimer) -> SearchResult:
        candidates, _ = self._candidates(req.query, timer)
        if not candidates:
            return SearchResult(ranked=[], stop_reason="no_match")
        with timer.stage("rerank"):
            scores = self.reranker.score(req.query, [self._notes[nid].text for nid in candidates])
        ranked = rank({nid: float(s) for nid, s in zip(candidates, scores, strict=True)})
        return SearchResult(ranked=ranked, trace={"reranker": self.reranker.name, "candidates": len(candidates)})


def mmr_order(relevance: np.ndarray, vectors: np.ndarray, lam: float) -> list[tuple[int, float]]:
    """Greedy MMR over all candidates: (index, MMR value at the moment it was selected), in selection order.

    Ties go to the earlier candidate, so the order is deterministic given the candidate order.
    """
    count = len(relevance)
    if count == 0:
        return []
    similarity = vectors @ vectors.T
    remaining = list(range(count))
    max_to_selected = np.full(count, -np.inf)
    order: list[tuple[int, float]] = []
    while remaining:
        penalty = np.where(np.isfinite(max_to_selected[remaining]), max_to_selected[remaining], 0.0)
        values = lam * relevance[remaining] - (1.0 - lam) * penalty
        pick = remaining[int(np.argmax(values))]
        order.append((pick, float(values.max())))
        remaining.remove(pick)
        max_to_selected = np.maximum(max_to_selected, similarity[:, pick])
    return order


class MMRHybrid(_HybridControl):
    plan_id = "p2m"

    def __init__(self, hybrid: HybridRetriever, lam: float = 0.7, depth: int = 50):
        super().__init__(hybrid, depth)
        self.lam = lam

    def _search(self, req: RetrievalRequest, timer: StageTimer) -> SearchResult:
        candidates, qvec = self._candidates(req.query, timer)
        dense = self.hybrid.dense
        candidates = [nid for nid in candidates if nid in dense._row]  # every fused turn is in the dense index
        if not candidates:
            return SearchResult(ranked=[], stop_reason="no_match")
        with timer.stage("mmr"):
            vectors = dense._emb[[dense._row[nid] for nid in candidates]]
            relevance = vectors @ qvec.astype(np.float32)
            order = mmr_order(relevance, vectors, self.lam)
        # Scores are made strictly decreasing in selection order so packing keeps the MMR order.
        ranked = [(candidates[index], float(len(order) - position)) for position, (index, _) in enumerate(order)]
        return SearchResult(ranked=ranked, trace={"mmr_lambda": self.lam, "candidates": len(candidates)})


def make_control(
    name: str, hybrid: HybridRetriever, reranker: Reranker | None, config: dict[str, Any]
) -> BaseRetriever:
    cfg = config["controls"]
    if name == "rerank":
        if reranker is None:
            raise ValueError("the rerank control needs a reranker; pass --reranker model|stub")
        return RerankedHybrid(hybrid, reranker, depth=cfg["rerank"]["depth"])
    if name == "mmr":
        return MMRHybrid(hybrid, lam=cfg["mmr"]["lambda"], depth=cfg["mmr"]["depth"])
    raise ValueError(f"unknown control {name!r}; expected one of {', '.join(CONTROL_NAMES)}")


def run_controls(
    dataset: Path,
    index_dir: Path,
    runs_dir: Path,
    controls: list[str],
    config: dict[str, Any],
    encoder: Encoder,
    reranker: Reranker | None,
    encoder_kind: str,
    limit: int | None = None,
) -> dict[str, Path]:
    """Runs each control over the dataset's questions from the persisted hybrid components; one run dir each."""
    questions = load_questions(dataset / "questions.jsonl")[:limit]
    notes_by_history = group_by_history(load_notes(dataset / "notes.jsonl"))
    loaded: dict[tuple[str, str], BaseRetriever] = {}

    def retriever(name: str, history: str) -> BaseRetriever:
        if (name, history) not in loaded:
            notes = notes_by_history[history]
            hybrid = load_plan("p2", index_dir, history, notes, encoder, config)
            assert isinstance(hybrid, HybridRetriever)
            control = make_control(name, hybrid, reranker, config)
            control.build(notes, None)
            loaded[(name, history)] = control
        return loaded[(name, history)]

    out: dict[str, Path] = {}
    for name in controls:
        plan = CONTROL_IDS[name]
        for q in questions[: config["warmup_queries"]]:
            retriever(name, q.history_id).retrieve(_request(q, plan, config))
        bundles = [retriever(name, q.history_id).retrieve(_request(q, plan, config)) for q in questions]
        run_dir = runs_dir / f"{CONTROL_NAMES[name]}-{dataset.name}-seed0-warm"
        run_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(run_dir / "bundles.jsonl", (to_dict(b) for b in bundles))
        resolved = {
            **config,
            "plan": plan,
            "plan_name": CONTROL_NAMES[name],
            "dataset": str(dataset),
            "index_dir": str(index_dir),
            "encoder_kind": encoder_kind,
            "encoder_name": encoder.name,
            "reranker_name": reranker.name if (reranker is not None and name == "rerank") else None,
            "seed": 0,
            "cache": "warm",
            "limit": limit,
        }
        (run_dir / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
        (run_dir / "env.json").write_text(json.dumps(capture_env(0, "warm"), indent=2))
        out[name] = run_dir
        print(f"wrote {run_dir}", flush=True)
    return out


def main(argv: list[str] | None = None) -> dict[str, Path]:
    parser = argparse.ArgumentParser(description="Run the hybrid + rerank and hybrid + MMR controls.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--index-dir", default=None, help="default: <dataset>/index")
    parser.add_argument("--controls", nargs="+", default=list(CONTROL_NAMES), choices=list(CONTROL_NAMES))
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--reranker", default="model", choices=["model", "stub"])
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    config = yaml.safe_load(Path(args.config).read_text())
    encoder = make_encoder(args.encoder, config)
    reranker = make_reranker(args.reranker, config) if "rerank" in args.controls else None
    index_dir = Path(args.index_dir) if args.index_dir else dataset / "index"
    return run_controls(
        dataset, index_dir, Path(args.runs_dir), args.controls, config, encoder, reranker, args.encoder, args.limit
    )
