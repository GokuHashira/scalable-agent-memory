"""Run one plan under one refresh policy over an update stream and write a self-describing run directory.

The loop is the sequential-feed protocol of `mem27.data.updates.stream_eval`: base notes are indexed, then
updates are applied in timestamp order, and each question is answered after every update dated at or before it.
On top of `bundles.jsonl` and `insert_traces.jsonl` (the files the freshness and maintenance metrics read) the
run directory gets:

  query_refresh.jsonl  refresh work that lazy policies moved onto queries
  index_health.jsonl   HNSW recall@10 against brute force at regular points of the stream (ann=hnsw only)
  maintenance.json     work per update (insert work + query-time refresh, with and without the work still
                       outstanding at the end), retrieval latency, build cost, where the embeddings came from,
                       and optional full-rebuild cost
  config.resolved.yaml, env.json

Score freshness afterwards with
  python -m mem27.eval.freshness --run <run> --data <dataset> --questions questions_stream.jsonl

Several plan x policy combinations of one dataset in one process: `mem27.retrieval.stream_matrix`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from mem27.retrieval.encoder import Encoder, make_encoder
from mem27.retrieval.maintained import COUNT_FIELDS, MS_FIELDS, VERSION_POLICIES, MaintainedMemory, RefreshPolicy
from mem27.retrieval.plans import PLAN_IDS, PLAN_NAMES, plan_id, plan_name
from mem27.retrieval.profiling import capture_env, peak_rss_mb
from mem27.schema import Note, RetrievalRequest, read_jsonl, to_dict, write_jsonl

DERIVED_MS_FIELDS = ("ann_ms", "summary_ms", "links_ms")  # the work a refresh policy can defer
REFRESH_OPS = ("summaries_refreshed", "links_refreshed")  # the same work as machine-independent counts
SUM_FIELDS = (*MS_FIELDS, "summary_tokens", *COUNT_FIELDS)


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


def _rss_mb() -> float | None:
    """Resident memory of this process right now (Linux); the peak is in `peak_rss_mb`."""
    statm = Path("/proc/self/statm")
    if not statm.exists():
        return None
    import resource

    return int(statm.read_text().split()[1]) * resource.getpagesize() / (1024 * 1024)


@dataclass
class EmbeddingCache:
    """Note embeddings of one dataset under one encoder, with the cost measured when they were computed live.

    `per_note_ms` is the mean time of embedding one update note on its own (what a cached run charges per
    insert); `base_embed_ms` is the batched embedding of the base corpus. Both come from the run that computed
    the vectors, so a cached run reports measured costs, never zero.
    """

    path: Path | None = None
    encoder: str | None = None
    vectors: dict[str, np.ndarray] = field(default_factory=dict)
    per_note_ms: float = 0.0
    base_embed_ms: float | None = None
    measured_on: str | None = None

    @classmethod
    def load(cls, path: Path, encoder: str) -> EmbeddingCache:
        saved = np.load(path, allow_pickle=False)
        cached_encoder = (str(saved["encoder"]) or None) if "encoder" in saved else None
        if cached_encoder is not None and cached_encoder != encoder:
            raise ValueError(
                f"{path} holds embeddings of encoder {cached_encoder!r} but this run uses {encoder!r}; "
                "pass another --emb-cache path or delete the file"
            )
        vectors = saved["emb"].astype(np.float32)
        base_ms = float(saved["base_embed_ms"]) if "base_embed_ms" in saved else float("nan")
        return cls(
            path=path,
            encoder=cached_encoder or encoder,
            vectors=dict(zip(saved["ids"].tolist(), vectors, strict=True)),
            per_note_ms=float(saved["embed_ms_per_note"]),
            base_embed_ms=None if np.isnan(base_ms) else base_ms,
            measured_on=(str(saved["measured_on"]) or None) if "measured_on" in saved else None,
        )

    def absorb(self, memory: MaintainedMemory) -> int:
        """Takes over the embeddings a run computed live; returns how many were new."""
        note_ids, emb = memory.export_embeddings()
        fresh = [(nid, row) for nid, row in zip(note_ids, emb, strict=True) if nid not in self.vectors]
        self.vectors.update((nid, row.astype(np.float32)) for nid, row in fresh)
        return len(fresh)

    def save(self) -> None:
        if self.path is None or not self.vectors:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        note_ids = list(self.vectors)
        emb = np.asarray([self.vectors[nid] for nid in note_ids], dtype=np.float16)
        np.savez(
            self.path,
            ids=np.asarray(note_ids),
            emb=emb,
            embed_ms_per_note=self.per_note_ms,
            base_embed_ms=np.nan if self.base_embed_ms is None else self.base_embed_ms,
            encoder=np.asarray(self.encoder or ""),
            measured_on=np.asarray(self.measured_on or ""),
        )


def _limited_stream(updates_path: Path, limit_updates: int | None) -> tuple[int, str | None]:
    """How many updates will be fed and, when the stream is cut short, the timestamp of the first one left out."""
    count, cutoff = 0, None
    for update in read_jsonl(updates_path):
        if limit_updates is not None and count >= limit_updates:
            cutoff = update["ts"]
            break
        count += 1
    return count, cutoff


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
    started = perf_counter()
    base = [Note.from_dict(row) for row in read_jsonl(dataset_dir / "notes.jsonl")]
    base_precomputed = sum(1 for note in base if note.note_id in memory.precomputed)
    began = perf_counter()
    memory.build(base)
    build_ms = (perf_counter() - began) * 1000.0
    updates_path = dataset_dir / "updates.jsonl"
    n_updates, cutoff = _limited_stream(updates_path, limit_updates)
    questions = sorted(read_jsonl(dataset_dir / questions_file), key=lambda q: q["question_date"])
    n_questions_total = len(questions)
    if cutoff is not None:
        # A question dated after the cut would be asked of a store that is missing updates it depends on.
        questions = [q for q in questions if q["question_date"] < cutoff]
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
    rss_before_flush = _rss_mb()
    outstanding = memory.flush()
    rebuild = memory.rebuild() if measure_rebuild else None

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "bundles.jsonl", bundles)
    write_jsonl(out_dir / "insert_traces.jsonl", traces)
    write_jsonl(out_dir / "query_refresh.jsonl", refresh)
    if health:
        write_jsonl(out_dir / "index_health.jsonl", health)
    elif (out_dir / "index_health.jsonl").exists():
        (out_dir / "index_health.jsonl").unlink()  # left by an earlier run into the same directory
    insert_total = sum(_work_ms(t) for t in traces)
    refresh_total = sum(_work_ms(r) for r in refresh)
    fed = max(1, len(traces))
    done = {name: sum(float(row.get(name) or 0.0) for row in (*traces, *refresh)) for name in SUM_FIELDS}
    with_outstanding = {name: done[name] + float(outstanding.get(name) or 0.0) for name in SUM_FIELDS}
    embedded = traces if memory.encoder is not None else []  # the BM25 plan embeds nothing
    live = [float(t["embed_ms"]) for t in embedded if not t.get("embed_cached")]
    latency = [b["latency_ms"]["total"] for b in bundles]
    search_only = [b["latency_ms"]["total"] - b["latency_ms"]["stages"].get("refresh", 0.0) for b in bundles]
    report = {
        "dataset": dataset_dir.name,
        "plan": memory.plan_id,
        "policy": memory.policy.name,
        "batch_size": memory.policy.batch_size,
        "ann": memory.vec.kind,
        "rebuild_every": memory.rebuild_every,
        "version_policy": memory.version_policy,
        "components": memory.components,
        "n_base_notes": len(base),
        "n_updates": len(traces),
        "n_questions": len(bundles),
        "n_questions_after_cut": n_questions_total - len(bundles),
        "limit_updates": limit_updates,
        "build_ms": build_ms,
        "build_work": memory.build_work,
        "embedding": {
            "base_notes_precomputed": base_precomputed,
            "base_notes_live": len(base) - base_precomputed if memory.encoder is not None else 0,
            "updates_live": len(live),
            "updates_cached": len(embedded) - len(live),
            "live_ms_per_update_note": float(np.mean(live)) if live else None,
            "cached_ms_charged_per_note": memory.precomputed_embed_ms if len(live) < len(embedded) else None,
            "dim": int(memory.vec.matrix.shape[1]) if memory.vec.n else 0,
        },
        "insert_work_ms": _summary([_work_ms(t) for t in traces]),
        "insert_fields": {
            name: _summary([float(t.get(name) or 0.0) for t in traces]) for name in (*MS_FIELDS, "summary_tokens")
        },
        "query_refresh_ms": _summary([_work_ms(r) for r in refresh]),
        "outstanding_at_end": outstanding,
        "work_ms_per_update": (insert_total + refresh_total) / fed,
        "work_ms_per_update_incl_outstanding": (insert_total + refresh_total + _work_ms(outstanding)) / fed,
        "derived_ms_per_update": sum(done[name] for name in DERIVED_MS_FIELDS) / fed,
        "derived_ms_per_update_incl_outstanding": sum(with_outstanding[name] for name in DERIVED_MS_FIELDS) / fed,
        "refresh_ops_per_update": sum(done[name] for name in REFRESH_OPS) / fed,
        "refresh_ops_per_update_incl_outstanding": sum(with_outstanding[name] for name in REFRESH_OPS) / fed,
        "per_update": {name: done[name] / fed for name in SUM_FIELDS},
        "per_update_incl_outstanding": {name: with_outstanding[name] / fed for name in SUM_FIELDS},
        "summary_tokens_per_update": done["summary_tokens"] / fed,
        "summary_tokens_per_update_incl_outstanding": with_outstanding["summary_tokens"] / fed,
        "retrieval_latency_ms": _summary(latency),
        "retrieval_latency_ms_excl_refresh": _summary(search_only),
        "stats_before_final_flush": stats_before_flush,
        "full_rebuild": rebuild,
        "full_rebuild_ms": _work_ms(rebuild) if rebuild else None,
        "memory": {
            "rss_mb_at_stream_end": rss_before_flush,
            "process_peak_rss_mb": peak_rss_mb(),  # high-water mark of the whole process, not of this run alone
            "embedding_matrix_mb": memory.vec.matrix.nbytes / (1024 * 1024) if memory.vec.n else 0.0,
        },
        "wall_s": perf_counter() - started,
    }
    (out_dir / "maintenance.json").write_text(json.dumps(report, indent=2))
    return report


def run_one(
    encoder: Encoder | None,
    config: dict[str, Any],
    dataset: Path,
    out: Path,
    *,
    plan: str,
    policy: str = "R0",
    batch_size: int = 100,
    ann: str = "flat",
    rebuild_every: int = 0,
    version_policy: str = "flag",
    all_components: bool = False,
    cache: EmbeddingCache | None = None,
    questions_file: str = "questions_stream.jsonl",
    health_points: int = 10,
    limit_updates: int | None = None,
    measure_rebuild: bool = False,
    seed: int = 0,
    resolved_extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """One plan x policy run into `out`, reusing (and afterwards extending) the embedding cache."""
    plan = plan_id(plan)
    dense = encoder is not None and (plan != "p0" or all_components)
    usable = cache if dense else None
    memory = MaintainedMemory(
        encoder if dense else None,
        config,
        plan=plan,
        policy=RefreshPolicy.named(policy, batch_size=batch_size),
        ann=ann,
        rebuild_every=rebuild_every,
        version_policy=version_policy,
        components=("summary", "links") if all_components else None,
        precomputed=usable.vectors if usable else None,
        precomputed_embed_ms=usable.per_note_ms if usable else 0.0,
    )
    report = run_stream(memory, dataset, out, config, questions_file, health_points, limit_updates, measure_rebuild)
    if usable is not None:
        emb = report["embedding"]
        if emb["updates_live"] and not emb["updates_cached"]:  # a fully live stream: the measured per-note cost
            usable.per_note_ms = emb["live_ms_per_update_note"]
            usable.measured_on = out.name
        if emb["base_notes_live"] and not emb["base_notes_precomputed"]:
            usable.base_embed_ms = float(memory.build_work["embed_ms"])
        if usable.absorb(memory):
            usable.save()
        emb["cache_path"] = str(usable.path) if usable.path else None
        emb["base_batch_embed_ms_live"] = usable.base_embed_ms
        emb["per_note_cost_measured_on"] = usable.measured_on
        (out / "maintenance.json").write_text(json.dumps(report, indent=2))
    resolved = {
        **config,
        "dataset": str(dataset),
        "policy": policy,
        "batch_size": batch_size,
        "ann": ann,
        "rebuild_every": rebuild_every,
        "version_policy": version_policy,
        "all_components": all_components,
        "questions_file": questions_file,
        "health_points": health_points,
        "limit_updates": limit_updates,
        "measure_rebuild": measure_rebuild,
        "seed": seed,
        **(resolved_extra or {}),
        "plan": plan,
        "plan_name": plan_name(plan),
        "encoder_name": encoder.name if dense and encoder else None,
        "embeddings_precomputed": report["embedding"]["base_notes_precomputed"] + report["embedding"]["updates_cached"],
    }
    (out / "config.resolved.yaml").write_text(yaml.safe_dump(resolved, sort_keys=True))
    (out / "env.json").write_text(json.dumps(capture_env(seed, "warm"), indent=2))
    return report


def open_cache(path: str | Path | None, encoder: Encoder | None) -> EmbeddingCache | None:
    """The embedding cache at `path` (loaded if the file exists, else empty and written by the first run)."""
    if path is None or encoder is None:
        return None
    path = Path(path)
    return EmbeddingCache.load(path, encoder.name) if path.exists() else EmbeddingCache(path=path, encoder=encoder.name)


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
    parser.add_argument(
        "--limit-updates",
        type=int,
        default=None,
        help="feed only the first N updates; questions dated after the cut are not asked",
    )
    parser.add_argument("--measure-rebuild", action="store_true", help="time a full rebuild at the end of the stream")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    config = yaml.safe_load(Path(args.config).read_text())
    plan = plan_id(args.plan)
    encoder = make_encoder(args.encoder, config) if plan != "p0" or args.all_components else None
    out = Path(args.out) if args.out else default_run_dir(plan, dataset, args.policy, args.ann)
    report = run_one(
        encoder,
        config,
        dataset,
        out,
        plan=plan,
        policy=args.policy,
        batch_size=args.batch_size,
        ann=args.ann,
        rebuild_every=args.rebuild_every,
        version_policy=args.version_policy,
        all_components=args.all_components,
        cache=open_cache(args.emb_cache, encoder),
        questions_file=args.questions_file,
        health_points=args.health_points,
        limit_updates=args.limit_updates,
        measure_rebuild=args.measure_rebuild,
        seed=args.seed,
        resolved_extra={"encoder_kind": args.encoder, "config_path": args.config, "emb_cache": args.emb_cache},
    )
    print(
        f"wrote {out}: {report['n_updates']} updates, {report['work_ms_per_update']:.3f} ms work/update, "
        f"p95 retrieval {report['retrieval_latency_ms']['p95']:.1f} ms"
    )
    return out
