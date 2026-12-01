"""Mem0 on the frozen setup: the open-source `mem0ai` library with the project's embedder, a counted writer
LLM, whole histories, and evidence bundles in the shared contract.

How Mem0 is used
  * One `mem0.Memory` per history, with Mem0's default vector store (Qdrant, in memory in this process, so
    both its semantic and its BM25 keyword scoring are active) and an in-memory history database. Telemetry is
    switched off before the library is imported. The BM25 encoder is fastembed's `Qdrant/bm25`; point
    FASTEMBED_CACHE_PATH at a pre-downloaded copy on machines without internet access.
  * Ingestion: every turn is added on its own, in conversation order, as `"[<session date>] <speaker>: <text>"`.
    Mem0's own pipeline does the rest (one extraction call to the writer LLM per add, embedding of the extracted
    memories, entity linking). The turn's note id travels in the memory metadata, so every stored memory is
    traceable to the turn it came from.
  * The writer is whatever is served at `--base-url` through Mem0's `vllm` provider; its client is wrapped so
    every call and token is counted, and so Qwen3 runs with thinking off and gpt-oss with low reasoning effort.
  * The embedder is the project's frozen encoder, substituted for Mem0's own, with queries and passages encoded
    the same way as everywhere else.
  * Retrieval: `Memory.search` with Mem0's default scoring, top 20. The bundle's passages are the retrieved
    *memories* (marked "[memory]"), packed under the 2,048-token budget; its note ids are the turns those
    memories were extracted from, which is what gold-turn recall is computed on. Answering and judging are done
    by the shared reader and judge.

Cost per ingested turn: LLM calls, prompt and completion tokens, texts embedded during ingestion, memories
stored, and seconds.

Run it with the interpreter of the environment that has `mem0ai` installed (scratch.cmsc848n/envs/memsys):

  PYTHONPATH=src:. envs/memsys/bin/python scripts/run_mem0_frozen.py --dataset data/locomo \\
      --base-url http://127.0.0.1:8001/v1 --out runs/mem0-locomo
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

os.environ.setdefault("MEM0_TELEMETRY", "False")  # must be set before mem0 is imported

from mem27.baselines.common import (  # noqa: E402
    CountingClient,
    CountingEncoder,
    Usage,
    load_histories,
    make_bundle,
    per_turn,
    turn_text,
)
from mem27.retrieval.base import pack_to_budget  # noqa: E402
from mem27.retrieval.encoder import make_encoder  # noqa: E402
from mem27.schema import Note, write_jsonl  # noqa: E402

PLAN = "mem0"
MAX_FAILED_ADDS_IN_A_ROW = 25  # isolated failures are counted; a run of them means the writer is unreachable
MEMORY_MARK = "[memory] "  # tells the reader's renderer that a passage is a derived memory, not a quoted turn


class FrozenEmbedder:
    """The project's encoder behind Mem0's embedding interface; counts what each history embeds."""

    def __init__(self, encoder: CountingEncoder, dims: int):
        self.encoder = encoder
        self.config = SimpleNamespace(embedding_dims=dims, model=encoder.name)
        self.texts = 0

    def embed(self, text: str, memory_action: str | None = None) -> list[float]:
        self.texts += 1
        if memory_action == "search":
            return self.encoder.encode_queries([text])[0].tolist()
        return self.encoder.encode_passages([text])[0].tolist()

    def embed_batch(self, texts: list[str], memory_action: str = "add") -> list[list[float]]:
        self.texts += len(texts)
        if memory_action == "search":
            return self.encoder.encode_queries(list(texts)).tolist()
        return self.encoder.encode_passages(list(texts)).tolist()


_FACTORY_LOCK = threading.Lock()


def make_memory(
    store: str, store_dir: Path, base_url: str, model: str, encoder: CountingEncoder, dims: int, usage: Usage
):
    """A Mem0 `Memory` wired to the frozen embedder and a counted client for the writer model.

    `store="qdrant"` is Mem0's default vector store, run in memory inside this process; it supports Mem0's
    keyword (BM25) scoring next to the semantic one. `store="faiss"` is semantic only and writes under
    `store_dir`.
    """
    from mem0 import Memory
    from mem0.utils import factory

    embedder = FrozenEmbedder(encoder, dims)
    if store == "qdrant":
        from qdrant_client import QdrantClient

        vector_store = {
            "provider": "qdrant",
            "config": {
                "collection_name": "mem0",
                "client": QdrantClient(location=":memory:"),  # Mem0's default would be a database in /tmp/qdrant
                "embedding_model_dims": dims,
            },
        }
    elif store == "faiss":
        vector_store = {
            "provider": "faiss",
            "config": {
                "collection_name": "mem0",
                "path": str(store_dir),  # Mem0's default is /tmp/faiss/<collection>; keep it under the run dir
                "distance_strategy": "cosine",
                "embedding_model_dims": dims,
            },
        }
    else:
        raise ValueError(f"unknown store {store!r}; expected 'qdrant' or 'faiss'")
    config = {
        "llm": {
            "provider": "vllm",
            "config": {"model": model, "vllm_base_url": base_url, "temperature": 0.0, "max_tokens": 2000},
        },
        "embedder": {"provider": "huggingface", "config": {"model": encoder.name, "embedding_dims": dims}},
        "vector_store": vector_store,
    }
    with _FACTORY_LOCK:  # Mem0 builds its embedder through a factory; hand it ours instead of loading a model
        original = factory.EmbedderFactory.create
        factory.EmbedderFactory.create = classmethod(lambda cls, *args, **kwargs: embedder)
        try:
            memory = Memory.from_config(config)
        finally:
            factory.EmbedderFactory.create = original
    memory.llm.client = CountingClient(memory.llm.client, usage, model)
    return memory, embedder


class DroppedResponses(logging.Handler):
    """Counts the writer responses Mem0 could not parse and therefore stored nothing for.

    Mem0 logs these ("Error parsing extraction response") and carries on, so they never surface as a failed
    add. `add` runs in the caller's thread, so counts are kept per thread: one history, one thread.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.ERROR)
        self._counts: dict[int, int] = {}
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        if record.getMessage().startswith("Error parsing extraction response"):
            with self._lock:
                self._counts[record.thread or 0] = self._counts.get(record.thread or 0, 0) + 1

    def here(self) -> int:
        with self._lock:
            return self._counts.get(threading.get_ident(), 0)


DROPPED = DroppedResponses()


def checkpoint_key(
    history: str, turns: int, questions: int, model: str, encoder: str, store: str, config: dict[str, Any]
) -> dict[str, Any]:
    """What a saved history must match to be reused instead of ingested again."""
    return {
        "history_id": history,
        "turns": turns,
        "questions": questions,
        "writer_model": model,
        "encoder": encoder,
        "store": store,
        "budget_tokens": config["budget_tokens"],
        "max_results": config["max_results"],
    }


def run_history(
    history: str,
    notes: list[Note],
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
    model: str,
    encoder: CountingEncoder,
    dims: int,
    config: dict[str, Any],
    out: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    usage = Usage()
    memory, embedder = make_memory(args.store, out / "stores" / history, args.base_url, model, encoder, dims, usage)
    began = time.perf_counter()
    stored = failed = in_a_row = 0
    dropped_before = DROPPED.here()
    for note in notes:
        date = note.metadata.get("date_raw") or note.ts
        message = {"role": "user", "name": note.role, "content": f"[{date}] {turn_text(note)}"}
        try:
            result = memory.add(
                [message], user_id=history, metadata={"note_id": note.note_id, "ts": note.ts, "created_at": note.ts}
            )
            stored += len(result.get("results", []))
            in_a_row = 0
        except Exception as exc:  # noqa: BLE001 - a failed add is counted and reported, never silently dropped
            failed += 1
            in_a_row += 1
            if in_a_row >= MAX_FAILED_ADDS_IN_A_ROW:
                raise RuntimeError(
                    f"{history}: {in_a_row} adds failed in a row (last: {str(exc)[:200]}); the writer endpoint is "
                    "probably gone, stopping instead of recording a history without memories"
                ) from exc
            if failed <= 3:
                print(f"[mem0] {history} {note.note_id}: add failed: {str(exc)[:200]}", flush=True)
    build_seconds = time.perf_counter() - began
    cost = {
        **usage.snapshot(),
        "embedded_texts": embedder.texts,
        "memories_stored": stored,
        "failed_adds": failed,
        "dropped_responses": DROPPED.here() - dropped_before,
        "build_seconds": build_seconds,
    }
    bundles = []
    for question in questions:
        began = time.perf_counter()
        found = memory.search(question["question"], filters={"user_id": history}, top_k=config["max_results"])
        items = [r for r in found.get("results", []) if (r.get("metadata") or {}).get("note_id")]
        packed = pack_to_budget(
            [r["metadata"]["note_id"] for r in items],
            [MEMORY_MARK + r["memory"] for r in items],
            [float(r.get("score") or 0.0) for r in items],
            config["budget_tokens"],
            config["max_results"],
        )
        bundles.append(
            make_bundle(
                question["question_id"],
                PLAN,
                packed.note_ids,
                packed.passages,
                packed.scores,
                (time.perf_counter() - began) * 1000.0,
                {"memories_found": len(items), "stop_reason": packed.stop_reason},
            )
        )
    info = {"history_id": history, "turns": len(notes), "questions": len(questions), "cost": cost}
    return bundles, info


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Mem0 on the frozen setup with cost accounting.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, help="run directory for bundles.jsonl and maintenance.json")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint of the writer model")
    parser.add_argument("--model", default=None, help="served model name (default: the endpoint's first model)")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--store", default="qdrant", choices=["qdrant", "faiss"], help="Mem0 vector store")
    parser.add_argument("--concurrency", type=int, default=5, help="histories ingested in parallel")
    parser.add_argument("--limit-histories", type=int, default=None)
    parser.add_argument("--limit-turns", type=int, default=None, help="only the first N turns per history (tests)")
    args = parser.parse_args(argv)

    from openai import OpenAI

    dataset, out = Path(args.dataset), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text())
    model = args.model or OpenAI(base_url=args.base_url, api_key="EMPTY").models.list().data[0].id
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    dims = int(encoder.encode_queries(["dimension probe"]).shape[1])
    notes, questions = load_histories(dataset)
    histories = sorted(notes)[: args.limit_histories]
    print(f"{len(histories)} histories, writer {model}, encoder {encoder.name} ({dims}-d)", flush=True)
    results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    lock = threading.Lock()

    logging.getLogger("mem0.memory.main").addHandler(DROPPED)
    partial = out / "partial"  # one file per finished history: a job that dies mid-ingest loses only what was running
    partial.mkdir(exist_ok=True)

    def work(history: str) -> None:
        turns = notes[history][: args.limit_turns]
        asked = questions.get(history, [])
        key = checkpoint_key(history, len(turns), len(asked), model, encoder.name, args.store, config)
        saved = partial / f"{history}.json"
        reused = False
        if saved.exists():
            previous = json.loads(saved.read_text())
            reused = previous.get("key") == key
        if reused:
            bundles, info = previous["bundles"], previous["info"]
        else:
            bundles, info = run_history(history, turns, asked, args, model, encoder, dims, config, out)
            scratch = saved.with_suffix(".tmp")
            scratch.write_text(json.dumps({"key": key, "bundles": bundles, "info": info}))
            scratch.replace(saved)
        with lock:
            results[history] = (bundles, info)
            cost = info["cost"]
            print(
                f"{time.strftime('%H:%M:%S')} {history}: {info['turns']} turns, {cost['llm_calls']:.0f} LLM calls, "
                f"{cost['llm_prompt_tokens'] + cost['llm_completion_tokens']:.0f} LLM tokens, "
                f"{cost['memories_stored']} memories, {cost['failed_adds']} failed adds, "
                f"{cost.get('dropped_responses', 0)} dropped responses, {cost['build_seconds']:.0f}s"
                + (" (reused from checkpoint)" if reused else ""),
                flush=True,
            )

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, histories))
    wall = time.perf_counter() - began

    write_jsonl(out / "bundles.jsonl", [b for h in histories for b in results[h][0]])
    infos = [results[h][1] for h in histories]
    turns = sum(info["turns"] for info in infos)
    total = {name: sum(info["cost"][name] for info in infos) for name in infos[0]["cost"]}
    report = {
        "system": "Mem0 (open-source mem0ai library)",
        "dataset": dataset.name,
        "writer_model": model,
        "encoder": encoder.name,
        "vector_store": args.store,
        "histories": len(histories),
        "turns": turns,
        "questions": sum(info["questions"] for info in infos),
        "wall_seconds": wall,
        "total": total,
        "per_turn": per_turn(total, turns),
        "per_history": infos,
    }
    try:
        import importlib.metadata as md

        report["mem0_version"] = md.version("mem0ai")
    except Exception:  # noqa: BLE001
        report["mem0_version"] = None
    (out / "maintenance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"turns": turns, "wall_seconds": round(wall, 1), **report["per_turn"]}, indent=2), flush=True)
    return report
