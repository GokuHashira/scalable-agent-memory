"""Run one plan under one refresh policy over an update stream and write a self-describing run directory.

The loop is the sequential-feed protocol of `mem27.data.updates.stream_eval`: base notes are indexed, then
updates are applied in timestamp order, and each question is answered after every update dated at or before it.
On top of `bundles.jsonl` and `insert_traces.jsonl` (the files the freshness and maintenance metrics read) the
run directory gets:

  query_refresh.jsonl  refresh work that lazy policies moved onto queries
  index_health.jsonl   HNSW recall@10 against brute force at regular points of the stream (ann=hnsw only)
  maintenance.json     work per update (insert work + query-time refresh, with and without the work still
                       outstanding at the end), retrieval latency, build cost and optional full-rebuild cost
  config.resolved.yaml, env.json

Score freshness afterwards with
  python -m mem27.eval.freshness --run <run> --data <dataset> --questions questions_stream.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from mem27.retrieval.encoder import make_encoder
from mem27.retrieval.maintained import MS_FIELDS, VERSION_POLICIES, MaintainedMemory, RefreshPolicy
from mem27.retrieval.plans import PLAN_IDS, PLAN_NAMES, plan_id, plan_name
from mem27.retrieval.profiling import capture_env
from mem27.schema import Note, RetrievalRequest, read_jsonl, to_dict, write_jsonl


def default_run_dir(plan: str, dataset_dir: Path, policy: str, ann: str) -> Path:
    return Path("runs") / f"{plan_name(plan)}-{dataset_dir.name}-{policy}-{ann}-stream"


def _summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "total": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "total": float(arr.sum()),
    }


def _work_ms(trace: dict[str, Any]) -> float:
    return sum(float(trace.get(name) or 0.0) for name in MS_FIELDS)


def _count_lines(path: Path) -> int:
    with path.open("rb") as src:
        return sum(1 for line in src if line.strip())


def load_embedding_cache(path: Path) -> tuple[dict[str, np.ndarray], float]:
    """Embeddings saved by an earlier run of the same dataset and encoder, with their per-note cost."""
    saved = np.load(path, allow_pickle=False)
    vectors = saved["emb"].astype(np.float32)
    return dict(zip(saved["ids"].tolist(), vectors, strict=True)), float(saved["embed_ms_per_note"])


def run_stream(
    memory: MaintainedMemory,
    dataset_dir: Path,
    out_dir: Path,
    config: dict[str, Any],
    questions_file: str = "questions_stream.jsonl",
    health_points: int = 10,
    limit_updates: int | None = None,
    measure_rebuild: bool = False,
) -> dict[str, Any]:
    base = [Note.from_dict(row) for row in read_jsonl(dataset_dir / "notes.jsonl")]
    began = perf_counter()
    memory.build(base)
    build_ms = (perf_counter() - began) * 1000.0
    questions = sorted(read_jsonl(dataset_dir / questions_file), key=lambda q: q["question_date"])
    updates_path = dataset_dir / "updates.jsonl"
    n_updates = _count_lines(updates_path)
    if limit_updates is not None:
        n_updates = min(n_updates, limit_updates)
    track_health = memory.vec.kind == "hnsw" and health_points > 0
    every = max(1, n_updates // health_points) if track_health else 0
    traces: list[dict[str, Any]] = []
    health: list[dict[str, Any]] = []
    if track_health and memory.vec.committed:
        health.append({"updates_fed": 0, "pending_ann": 0, **memory.index_health()})

    def feed(update: dict[str, Any]) -> None:
        if traces and update["ts"] < traces[-1]["ts"]:
            raise ValueError(f"{updates_path} is not in timestamp order at {update['update_id']}; regenerate it")
        trace = memory.apply_update(update)
        traces.append(
            {
                "update_id": update["update_id"],
                "ts": update["ts"],
                "op": update["op"],
                "explicit": update.get("explicit"),
                **trace,
            }
        )
        if every and len(traces) % every == 0 and memory.vec.committed:
            health.append({"updates_fed": len(traces), "pending_ann": memory.vec.pending, **memory.index_health()})

    def updates() -> Iterator[dict[str, Any]]:
        for count, update in enumerate(read_jsonl(updates_path)):
            if count >= n_updates:
                return
            yield update

    stream = updates()
    pending = next(stream, None)
    bundles = []
    for question in questions:
        while pending is not None and pending["ts"] <= question["question_date"]:
            feed(pending)
            pending = next(stream, None)
        request = RetrievalRequest(
            query=question["question"],
            budget_ms=config["budget_ms"],
            budget_tokens=config["budget_tokens"],
            max_results=config["max_results"],
            as_of_time=question.get("as_of_time") or question["question_date"],
            plan=memory.plan_id,
            question_id=question["question_id"],
        )
        bundles.append({**to_dict(memory.retrieve(request)), "updates_fed": len(traces)})
    while pending is not None:  # the rest of the stream still costs maintenance and still ages the index
        feed(pending)
        pending = next(stream, None)

    refresh = list(memory.query_refresh)
    stats_before_flush = memory.stats()
    outstanding = memory.flush()
    rebuild = memory.rebuild() if measure_rebuild else None

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "bundles.jsonl", bundles)
    write_jsonl(out_dir / "insert_traces.jsonl", traces)
    write_jsonl(out_dir / "query_refresh.jsonl", refresh)
    if health:
        write_jsonl(out_dir / "index_health.jsonl", health)
    insert_total = sum(_work_ms(t) for t in traces)
    refresh_total = sum(_work_ms(r) for r in refresh)
    token_total = sum(int(row.get("summary_tokens") or 0) for row in (*traces, *refresh))
    fed = max(1, len(traces))
    latency = [b["latency_ms"]["total"] for b in bundles]
    search_only = [b["latency_ms"]["total"] - b["latency_ms"]["stages"].get("refresh", 0.0) for b in bundles]
    report = {
        "plan": memory.plan_id,
        "policy": memory.policy.name,
        "ann": memory.vec.kind,
        "rebuild_every": memory.rebuild_every,
        "version_policy": memory.version_policy,
        "n_base_notes": len(base),
        "n_updates": len(traces),
        "n_questions": len(bundles),
        "build_ms": build_ms,
        "build_work": memory.build_work,
        "insert_work_ms": _summary([_work_ms(t) for t in traces]),
        "insert_fields": {
            name: _summary([float(t.get(name) or 0.0) for t in traces]) for name in (*MS_FIELDS, "summary_tokens")
        },
        "query_refresh_ms": _summary([_work_ms(r) for r in refresh]),
        "outstanding_at_end": outstanding,
        "work_ms_per_update": (insert_total + refresh_total) / fed,
        "work_ms_per_update_incl_outstanding": (insert_total + refresh_total + _work_ms(outstanding)) / fed,
        "summary_tokens_per_update": token_total / fed,
        "summary_tokens_per_update_incl_outstanding": (token_total + int(outstanding["summary_tokens"])) / fed,
        "retrieval_latency_ms": _summary(latency),
        "retrieval_latency_ms_excl_refresh": _summary(search_only),
        "stats_before_final_flush": stats_before_flush,
        "full_rebuild": rebuild,
        "full_rebuild_ms": _work_ms(rebuild) if rebuild else None,
    }
    (out_dir / "maintenance.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description="Run one plan and refresh policy over an update stream.")
    parser.add_argument("--plan", required=True, choices=[*PLAN_NAMES.values(), *PLAN_IDS])
    parser.add_argument("--dataset", required=True, help="directory with notes.jsonl, updates.jsonl and questions")
    parser.add_argument("--policy", default="R0", choices=["R0", "R1", "R2", "adaptive"])
    parser.add_argument("--batch-size", type=int, default=100, help="R2: updates per flush")
    parser.add_argument("--ann", default="flat", choices=["flat", "hnsw"])
    parser.add_argument("--rebuild-every", type=int, default=0, help="hnsw: full graph rebuild every M inserts")
    parser.add_argument("--version-policy", default="flag", choices=list(VERSION_POLICIES))
    parser.add_argument("--all-components", action="store_true", help="maintain summaries and links for any plan")
    parser.add_argument("--questions-file", default="questions_stream.jsonl")
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--emb-cache", default=None, help=".npz of note embeddings; written if absent, reused if not")
    parser.add_argument("--health-points", type=int, default=10, help="hnsw: index-health checks over the stream")
    parser.add_argument("--limit-updates", type=int, default=None)
    parser.add_argument("--measure-rebuild", action="store_true", help="time a full rebuild at the end of the stream")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    config = yaml.safe_load(Path(args.config).read_text())
    plan = plan_id(args.plan)
    encoder = make_encoder(args.encoder, config) if plan != "p0" or args.all_components else None
    precomputed: dict[str, np.ndarray] = {}
    cached_ms = 0.0
    cache_path = Path(args.emb_cache) if args.emb_cache else None
    if cache_path is not None and cache_path.exists() and encoder is not None:
        precomputed, cached_ms = load_embedding_cache(cache_path)
    memory = MaintainedMemory(
        encoder,
        config,
        plan=plan,
        policy=RefreshPolicy.named(args.policy, batch_size=args.batch_size),
        ann=args.ann,
        rebuild_every=args.rebuild_every,
        version_policy=args.version_policy,
        components=("summary", "links") if args.all_components else None,
        precomputed=precomputed,
        precomputed_embed_ms=cached_ms,
    )
    out = Path(args.out) if args.out else default_run_dir(plan, dataset, args.policy, args.ann)
    report = run_stream(
        memory, dataset, out, config, args.questions_file, args.health_points, args.limit_updates, args.measure_rebuild
    )
    if cache_path is not None and not cache_path.exists() and encoder is not None:
        note_ids, emb = memory.export_embeddings()
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        per_note = report["insert_fields"]["embed_ms"]["mean"]
        np.savez(cache_path, ids=np.asarray(note_ids), emb=emb, embed_ms_per_note=per_note)
    resolved = {
        **config,
        **{k: v for k, v in vars(args).items() if k != "out"},
        "plan": plan,
        "plan_name": plan_name(plan),
        "encoder_name": encoder.name if encoder else None,
        "embeddings_precomputed": len(precomputed),
    }
    (out / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    (out / "env.json").write_text(json.dumps(capture_env(args.seed, "warm"), indent=2))
    print(
        f"wrote {out}: {report['n_updates']} updates, {report['work_ms_per_update']:.3f} ms work/update, "
        f"p95 retrieval {report['retrieval_latency_ms']['p95']:.1f} ms"
    )
    return out
