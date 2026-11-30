"""Maintenance cost per ingested turn for the simple plans, measured by feeding a dataset one note at a time.

Each history starts empty and receives its notes in timestamp order through `MaintainedMemory.insert`, with
every derived component maintained (summaries and links) under one refresh policy. The per-insert traces give
the cost columns of the headline table for the non-LLM systems:

  embedding calls per turn   one for the turn, plus one for every session summary that is (re)built
  link updates per turn      semantic links created or replaced when the turn is inserted
  LLM calls / LLM tokens     always 0: summaries are extractive and links are deterministic
  ms per turn                embed, BM25, vector index, summary and link time, and their sum
  summary tokens per turn    tokens of the sessions re-summarised (what an LLM summariser would have read)

Deferred policies (R1 lazy, R2 batched) are flushed at the end of each history and the flush is included, so the
totals compare like with like; query-time refresh does not arise because no queries are issued.

  python scripts/ingest_cost.py --dataset data/locomo --policies R0 R2 --out docs/final/ingest_cost_locomo
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from mem27.retrieval.encoder import Encoder, make_encoder
from mem27.retrieval.maintained import MS_FIELDS, MaintainedMemory, RefreshPolicy
from mem27.schema import Note, read_jsonl


class CountingEncoder:
    """Wraps an encoder and counts passage-encoding calls and texts (queries are not counted)."""

    def __init__(self, inner: Encoder):
        self.inner = inner
        self.name = inner.name
        self.calls = 0
        self.texts = 0

    def encode_passages(self, texts):
        self.calls += 1
        self.texts += len(texts)
        return self.inner.encode_passages(texts)

    def encode_queries(self, texts):
        return self.inner.encode_queries(texts)


def _link_count(memory: MaintainedMemory) -> int:
    return sum(len(links) for links in memory._sem.values())


def ingest_history(notes: list[Note], encoder: CountingEncoder, config: dict[str, Any], policy: str, batch: int):
    """Feeds one history from empty; returns per-turn traces (with link-update counts) and the final flush."""
    memory = MaintainedMemory(
        encoder,
        config,
        plan="bounded",
        policy=RefreshPolicy.named(policy, batch_size=batch),
        components=("summary", "links"),
    )
    memory.build([])
    ordered = sorted(notes, key=lambda n: (n.ts, n.session_id, n.turn_idx))
    traces = []
    for note in ordered:
        texts_before = encoder.texts
        links_before = {row: list(links) for row, links in memory._sem.items()} if len(memory) < 400 else None
        trace = memory.insert(note)
        if note.is_session_parent:
            continue
        trace["embedding_texts"] = encoder.texts - texts_before
        if links_before is not None:  # exact count of links created or replaced, on small stores only
            changed = sum(1 for row, links in memory._sem.items() if links_before.get(row) != links)
            trace["link_lists_changed"] = changed
        traces.append(trace)
    texts_before = encoder.texts
    flush = memory.flush()
    flush["embedding_texts"] = encoder.texts - texts_before
    return traces, flush, {"turns": len(memory), "semantic_links": _link_count(memory), **memory.stats()}


def _per_turn(traces: list[dict[str, Any]], flushes: list[dict[str, Any]], name: str) -> float:
    return (sum(float(t[name]) for t in traces) + sum(float(f[name]) for f in flushes)) / len(traces)


def summarise(traces: list[dict[str, Any]], flushes: list[dict[str, Any]]) -> dict[str, Any]:
    work = np.array([sum(float(t[name]) for name in MS_FIELDS) for t in traces])
    flush_ms = sum(float(f[name]) for f in flushes for name in MS_FIELDS)
    total_ms = float(work.sum() + flush_ms)
    out: dict[str, Any] = {
        "turns": len(traces),
        "llm_calls_per_turn": 0.0,
        "llm_tokens_per_turn": 0.0,
        "embedding_texts_per_turn": _per_turn(traces, flushes, "embedding_texts"),
        "summary_tokens_per_turn": _per_turn(traces, flushes, "summary_tokens"),
        "work_ms_per_turn": total_ms / len(traces),
        "work_ms_p50": float(np.percentile(work, 50)),
        "work_ms_p95": float(np.percentile(work, 95)),
        "deferred_ms_share": flush_ms / total_ms if total_ms else 0.0,
    }
    for name in MS_FIELDS:
        out[f"{name}_per_turn"] = _per_turn(traces, flushes, name)
    counted = [t["link_lists_changed"] for t in traces if "link_lists_changed" in t]
    if counted:
        out["link_lists_changed_per_turn"] = float(np.mean(counted))
        out["link_lists_changed_counted_on"] = len(counted)
    return out


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Maintenance cost per ingested turn: simple plans on {report['dataset']}",
        "",
        f"{report['histories']} histories, {report['turns']} turns, encoder `{report['encoder']}`. Every history is "
        "fed from empty, one turn at a time, with session summaries and semantic links maintained. No LLM is called.",
        "",
        "| policy | LLM calls | embedded texts | summary tokens | link lists changed | ms: embed | ms: BM25 "
        "| ms: index | ms: summary | ms: links | ms total | p95 ms |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for policy, row in report["policies"].items():
        # Link-list changes are counted at insert time, so the column only describes the eager policy.
        eager = policy == "R0" and "link_lists_changed_per_turn" in row
        links = f"{row['link_lists_changed_per_turn']:.2f}" if eager else "—"
        lines.append(
            f"| {policy} | 0 | {row['embedding_texts_per_turn']:.2f} | {row['summary_tokens_per_turn']:.0f} | "
            f"{links} | {row['embed_ms_per_turn']:.2f} | {row['bm25_ms_per_turn']:.3f} | "
            f"{row['ann_ms_per_turn']:.3f} | {row['summary_ms_per_turn']:.2f} | {row['links_ms_per_turn']:.3f} | "
            f"{row['work_ms_per_turn']:.2f} | {row['work_ms_p95']:.2f} |"
        )
    lines += [
        "",
        "All columns are per ingested turn. *Embedded texts* counts the turn itself plus re-embedded session "
        "summaries. *Summary tokens* is the size of the sessions re-summarised. *Link lists changed* is the number "
        "of notes whose semantic-link list changed on an insert (eager policy only, counted while a history has "
        "under 400 turns). Deferred work (R1, R2) is flushed at the end of each history and included.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Measure simple-plan maintenance cost per ingested turn.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--policies", nargs="+", default=["R0", "R2"], choices=["R0", "R1", "R2"])
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--limit-histories", type=int, default=None)
    parser.add_argument("--out", required=True, help="output prefix; writes <out>.md and <out>.json")
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    config = yaml.safe_load(Path(args.config).read_text())
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    by_history: dict[str, list[Note]] = defaultdict(list)
    for row in read_jsonl(dataset / "notes.jsonl"):
        by_history[row["history_id"]].append(Note.from_dict(row))
    histories = sorted(by_history)[: args.limit_histories]
    encoder.encode_passages(["warm up"])  # first call pays model start-up; keep it out of the per-turn numbers
    report: dict[str, Any] = {
        "dataset": dataset.name,
        "encoder": encoder.name,
        "histories": len(histories),
        "turns": sum(1 for h in histories for n in by_history[h] if not n.is_session_parent),
        "policies": {},
    }
    for policy in args.policies:
        began = perf_counter()
        traces, flushes = [], []
        for history in histories:
            history_traces, flush, _ = ingest_history(by_history[history], encoder, config, policy, args.batch_size)
            traces += history_traces
            flushes.append(flush)
        report["policies"][policy] = {**summarise(traces, flushes), "wall_seconds": perf_counter() - began}
        print(f"{policy}: {report['policies'][policy]['work_ms_per_turn']:.2f} ms/turn", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(report, indent=2))
    Path(f"{out}.md").write_text(to_markdown(report))
    print(Path(f"{out}.md").read_text())
    return report
