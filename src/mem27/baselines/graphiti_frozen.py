"""Graphiti (Zep's temporal knowledge-graph memory) on the frozen setup: the open-source `graphiti-core` library
with the project's embedder, a counted writer LLM, whole histories, and evidence bundles in the shared contract.

How Graphiti is used
  * Graph database: Relate (`relate-db`), the embedded graph database graphiti-core ships a driver for. It runs
    inside this Python process (no server, no Docker, no network), so it works on a compute node. One in-memory
    graph per history (`--graph-dir` keeps them on disk instead). Kuzu, the earlier embedded option, is no longer
    supported by graphiti-core 0.32.
  * Ingestion: every turn of a history is one episode, in conversation order, added one at a time
    (`Graphiti.add_episode`, source "message"): group_id = history id, name = note id, body = "Speaker: text",
    reference_time = the session date of the turn (UTC). Graphiti's own pipeline does the rest (entity
    extraction, entity resolution, fact extraction, fact resolution and invalidation, summaries).
    Histories run in parallel threads, each with its own event loop and graph.
  * Writer LLM: Graphiti's `OpenAIGenericClient` against the vLLM server, in its default structured-output mode
    (`response_format = {"type": "json_schema", ...}`, which vLLM 0.11 turns into constrained decoding). The
    small-model slot uses the same model. Its OpenAI client is wrapped so every call and token is counted and
    Qwen3 runs with thinking off. Temperature is Graphiti's own default (1.0): at temperature 0 the writer sometimes
    loops on one fact until the output cap, and Graphiti's retries then repeat the identical loop (Dec 2 preflight);
    replies are capped at 4,096 tokens (normal replies are under a few hundred) so a runaway fails in seconds.
  * Embedder: the frozen encoder behind Graphiti's `EmbedderClient`: every text Graphiti embeds while building
    the graph (entity names, facts, dedupe probes) as a passage; the question at search time as a query.
  * Reranker: none. Search uses Graphiti's RRF recipe (BM25 + cosine, fused by reciprocal rank), which needs no
    cross-encoder; the cross-encoder slot holds a client that raises if anything ever calls it.
  * Retrieval: `Graphiti.search_` scoped to the history's group id, recipe COMBINED_HYBRID_SEARCH_RRF without the
    community layer (no communities are built), up to 20 items per layer. Episodes (quoted turns) and facts are
    interleaved by rank (episode 1, fact 1, episode 2, fact 2, ...), then entity summaries by rank. Episodes are
    passed as the original turn text; facts and entity summaries are marked "[memory]". Every item carries the
    note id of the turn it came from (episode uuid -> note id; a fact's first source episode; an entity's first
    mentioning episode); all source note ids are kept in the trace. Packed under the 2,048-token budget.
    The same search packed with derived memories only (facts and entity summaries, no quoted turns) is written
    to <out>/memory_only/bundles.jsonl, for comparison with systems whose bundles hold memories only (Mem0).

Cost per ingested turn: LLM calls, prompt and completion tokens, texts embedded, failed episodes, unusable
writer responses, and seconds.

Run it with the interpreter of the environment that has `graphiti-core` installed (scratch.cmsc848n/envs/graphiti):

  PYTHONPATH=src:. envs/graphiti/bin/python scripts/run_graphiti_frozen.py --dataset data/locomo \\
      --base-url http://127.0.0.1:8001/v1 --out runs/graphiti-locomo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

os.environ.setdefault("GRAPHITI_TELEMETRY_ENABLED", "false")  # must be set before graphiti_core is imported

from mem27.baselines.common import (  # noqa: E402
    CountingEncoder,
    Usage,
    load_histories,
    make_bundle,
    per_turn,
    turn_text,
)
from mem27.eval.judge import extra_body_for  # noqa: E402
from mem27.retrieval.base import pack_to_budget  # noqa: E402
from mem27.retrieval.encoder import make_encoder  # noqa: E402
from mem27.schema import Note, write_jsonl  # noqa: E402

PLAN = "graphiti"
MAX_FAILED_EPISODES_IN_A_ROW = 25  # isolated failures are counted; a run of them means the writer is unreachable
MEMORY_MARK = "[memory] "  # tells the reader's renderer that a passage is a derived memory, not a quoted turn
PREVIOUS_EPISODES = 10  # Graphiti's default context window (RELEVANT_SCHEMA_LIMIT), given in conversation order
SOURCE_DESCRIPTION = "LoCoMo conversation"


def reference_time(note: Note) -> datetime:
    """The turn's session date as a timezone-aware UTC datetime; a missing or malformed date is an error."""
    if not note.ts:
        raise ValueError(f"{note.note_id}: no session date (ts)")
    try:
        when = datetime.fromisoformat(note.ts)
    except ValueError as exc:
        raise ValueError(f"{note.note_id}: bad session date {note.ts!r}") from exc
    return when.replace(tzinfo=timezone.utc) if when.tzinfo is None else when.astimezone(timezone.utc)


class WriterStats:
    """Counts writer replies Graphiti cannot use, per history (one history per event loop and thread)."""

    def __init__(self) -> None:
        self.unusable = 0  # empty, not JSON, cut off at max_tokens, or not matching the requested schema
        self.failed_calls = 0  # generate_response raised after Graphiti's own retries
        self.examples: list[str] = []

    def note(self, what: str) -> None:
        if len(self.examples) < 5:
            self.examples.append(what[:300])


def _usable_json(text: str) -> bool:
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient

    try:
        json.loads(OpenAIGenericClient._strip_code_fences(text))
        return True
    except Exception:  # noqa: BLE001
        return False


class _AsyncCountingCompletions:
    """`chat.completions` of an `AsyncOpenAI` client that counts every call and applies the per-model settings."""

    def __init__(self, inner: Any, usage: Usage, model: str, stats: WriterStats):
        self._inner, self._usage, self._stats = inner, usage, stats
        self._extra_body = extra_body_for(model) or {}

    async def create(self, **kwargs: Any) -> Any:
        if self._extra_body:
            kwargs["extra_body"] = {**self._extra_body, **(kwargs.get("extra_body") or {})}
        began = time.perf_counter()
        reply = await self._inner.create(**kwargs)
        usage = getattr(reply, "usage", None)
        self._usage.add(
            llm_calls=1,
            llm_prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            llm_completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            llm_seconds=time.perf_counter() - began,
        )
        choice = reply.choices[0] if reply.choices else None
        text = (choice.message.content or "") if choice is not None else ""
        if choice is None or choice.finish_reason == "length" or not text.strip() or not _usable_json(text):
            self._stats.unusable += 1
            self._stats.note(f"finish={getattr(choice, 'finish_reason', None)} text={text[:200]!r}")
        return reply


class AsyncCountingClient:
    """Wraps an `openai.AsyncOpenAI` client owned by Graphiti so every chat completion is counted."""

    def __init__(self, client: Any, usage: Usage, model: str, stats: WriterStats):
        self._client = client
        self.chat = type("Chat", (), {})()
        self.chat.completions = _AsyncCountingCompletions(client.chat.completions, usage, model, stats)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


def make_llm_client(
    base_url: str, model: str, usage: Usage, stats: WriterStats, max_tokens: int, timeout: float, temperature: float
):
    """Graphiti's client for OpenAI-compatible servers, counted and schema-checked."""
    from graphiti_core.llm_client.config import LLMConfig
    from graphiti_core.llm_client.openai_generic_client import OpenAIGenericClient
    from openai import AsyncOpenAI

    class CheckedClient(OpenAIGenericClient):
        """Counts replies that parse as JSON but do not match the response model, and calls that fail outright.

        The reply is passed on unchanged either way, so Graphiti behaves exactly as it does by default."""

        async def generate_response(self, messages, response_model=None, *args: Any, **kwargs: Any):
            try:
                result = await super().generate_response(messages, response_model, *args, **kwargs)
            except Exception as exc:
                stats.failed_calls += 1
                stats.note(f"call failed: {type(exc).__name__}: {exc}")
                raise
            if response_model is not None:
                try:
                    response_model.model_validate(result)
                except Exception as exc:  # noqa: BLE001
                    stats.unusable += 1
                    stats.note(f"schema mismatch for {response_model.__name__}: {str(exc)[:200]}")
            return result

    config = LLMConfig(
        api_key="EMPTY",
        model=model,
        small_model=model,
        base_url=base_url,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    raw = AsyncOpenAI(api_key="EMPTY", base_url=base_url, timeout=timeout, max_retries=2)
    return CheckedClient(
        config=config,
        client=AsyncCountingClient(raw, usage, model, stats),
        max_tokens=max_tokens,
        structured_output_mode="json_schema",
    )


def make_embedder(encoder: CountingEncoder, dims: int):
    from graphiti_core.embedder.client import EmbedderClient, EmbedderConfig

    class FrozenEmbedder(EmbedderClient):
        """The project's encoder behind Graphiti's embedding interface; counts what one history embeds."""

        def __init__(self) -> None:
            self.config = EmbedderConfig(embedding_dim=dims)
            self.texts = 0

        @staticmethod
        def _texts(input_data: Any) -> list[str]:
            if isinstance(input_data, str):
                return [input_data]
            items = list(input_data)
            if items and not all(isinstance(t, str) for t in items):
                raise TypeError("FrozenEmbedder embeds text only, not token ids")
            return items

        async def create(self, input_data: Any) -> list[float]:
            texts = self._texts(input_data)
            self.texts += len(texts)
            return (await asyncio.to_thread(encoder.encode_passages, texts))[0].tolist()

        async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
            if not input_data_list:
                return []
            self.texts += len(input_data_list)
            return (await asyncio.to_thread(encoder.encode_passages, list(input_data_list))).tolist()

    return FrozenEmbedder()


def make_no_reranker():
    from graphiti_core.cross_encoder.client import CrossEncoderClient

    class NoReranker(CrossEncoderClient):
        """Placeholder for Graphiti's cross-encoder slot: the RRF recipe never calls it, and it must not."""

        async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
            raise RuntimeError("the cross-encoder was called, but this run uses an RRF recipe without reranking")

    return NoReranker()


def search_config(limit: int):
    from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF

    config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
    config.community_config = None  # no communities are built (update_communities=False, Graphiti's default)
    config.limit = limit
    return config


def _day(when: datetime | None) -> str | None:
    return when.strftime("%d %B %Y").lstrip("0") if when else None


def fact_passage(edge: Any) -> str:
    """A fact with its validity interval, as in Zep's context string."""
    began, ended = _day(edge.valid_at), _day(edge.invalid_at)
    if began and ended:
        return f"{MEMORY_MARK}{edge.fact} (valid {began} to {ended})"
    if began:
        return f"{MEMORY_MARK}{edge.fact} (valid from {began})"
    return MEMORY_MARK + edge.fact


def merge_results(
    found: Any, episode_notes: dict[str, str], node_episodes: dict[str, list[str]], texts: dict[str, str]
):
    """One ranked list from Graphiti's search results.

    Episodes and facts interleaved by rank (episode 1, fact 1, episode 2, ...), then entity summaries by rank.
    Each item: (note id, passage, score, all source note ids, kind). Items that map to no turn are dropped.
    """
    episodes, facts, entities = [], [], []
    for ep, score in zip(found.episodes, found.episode_reranker_scores or [0.0] * len(found.episodes)):
        note = episode_notes.get(ep.uuid)
        if note:
            episodes.append((note, texts.get(note, ep.content), float(score), [note], "episode"))
    for edge, score in zip(found.edges, found.edge_reranker_scores or [0.0] * len(found.edges)):
        notes = [episode_notes[u] for u in (edge.episodes or []) if u in episode_notes]
        if notes:
            facts.append((notes[0], fact_passage(edge), float(score), notes, "fact"))
    for node, score in zip(found.nodes, found.node_reranker_scores or [0.0] * len(found.nodes)):
        notes = [episode_notes[u] for u in node_episodes.get(node.uuid, []) if u in episode_notes]
        summary = (node.summary or "").strip()
        if notes and summary:
            entities.append((notes[0], f"{MEMORY_MARK}{node.name}: {summary}", float(score), notes, "entity"))
    merged = []
    for rank in range(max(len(episodes), len(facts))):
        merged.extend(group[rank] for group in (episodes, facts) if rank < len(group))
    return merged + entities


async def _close(driver: Any) -> None:
    try:
        await driver.close()
    except Exception:  # noqa: BLE001
        pass


async def run_history_async(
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
    from graphiti_core import Graphiti
    from graphiti_core.driver.relate_driver import RelateDriver
    from graphiti_core.nodes import EpisodeType

    for note in notes:  # fail loudly on a bad date before spending any LLM call
        reference_time(note)
    usage, stats = Usage(), WriterStats()
    if args.graph_dir:
        path = Path(args.graph_dir) / f"{history}.relate"
        path.parent.mkdir(parents=True, exist_ok=True)
        driver = RelateDriver(str(path))
    else:
        driver = RelateDriver(":memory:")
    embedder = make_embedder(encoder, dims)
    graphiti = Graphiti(
        graph_driver=driver,
        llm_client=make_llm_client(args.base_url, model, usage, stats, args.max_tokens, args.timeout, args.temperature),
        embedder=embedder,
        cross_encoder=make_no_reranker(),
    )
    try:
        await graphiti.build_indices_and_constraints()
        began = time.perf_counter()
        episode_notes: dict[str, str] = {}
        node_episodes: dict[str, list[str]] = {}
        order: list[str] = []
        failed = in_a_row = 0
        entities_seen: set[str] = set()
        facts_written = 0
        for note in notes:
            try:
                result = await graphiti.add_episode(
                    name=note.note_id,
                    episode_body=turn_text(note),
                    source_description=SOURCE_DESCRIPTION,
                    reference_time=reference_time(note),
                    source=EpisodeType.message,
                    group_id=history,
                    previous_episode_uuids=order[-PREVIOUS_EPISODES:],
                )
                in_a_row = 0
            except Exception as exc:  # noqa: BLE001 - a failed episode is counted and reported, never silently dropped
                failed += 1
                in_a_row += 1
                if in_a_row >= MAX_FAILED_EPISODES_IN_A_ROW:
                    raise RuntimeError(
                        f"{history}: {in_a_row} episodes failed in a row (last: {str(exc)[:200]}); the writer "
                        "endpoint is probably gone, stopping instead of recording a history without memories"
                    ) from exc
                if failed <= 3:
                    print(f"[graphiti] {history} {note.note_id}: episode failed: {str(exc)[:300]}", flush=True)
                continue
            episode_notes[result.episode.uuid] = note.note_id
            order.append(result.episode.uuid)
            for link in result.episodic_edges:
                node_episodes.setdefault(link.target_node_uuid, []).append(result.episode.uuid)
            entities_seen.update(n.uuid for n in result.nodes)
            facts_written += len(result.edges)
        build_seconds = time.perf_counter() - began
        cost = {
            **usage.snapshot(),
            "embedded_texts": embedder.texts,
            "episodes_stored": len(order),
            "entities": len(entities_seen),
            "facts_extracted": facts_written,
            "failed_episodes": failed,
            "unusable_responses": stats.unusable,
            "failed_llm_calls": stats.failed_calls,
            "build_seconds": build_seconds,
        }
        if stats.examples:
            print(f"[graphiti] {history}: writer problems, e.g. {stats.examples[:2]}", flush=True)

        texts = {note.note_id: turn_text(note) for note in notes}
        recipe = search_config(config["max_results"])
        bundles = []
        for question in questions:
            began = time.perf_counter()
            trace: dict[str, Any] = {}
            try:
                vector = (await asyncio.to_thread(encoder.encode_queries, [question["question"]]))[0].tolist()
                found = await graphiti.search_(
                    question["question"], config=recipe, group_ids=[history], query_vector=vector
                )
                items = merge_results(found, episode_notes, node_episodes, texts)
                trace = {
                    "episodes_found": len(found.episodes),
                    "facts_found": len(found.edges),
                    "entities_found": len(found.nodes),
                }
            except Exception as exc:  # noqa: BLE001 - an empty bundle with the reason, never a missing one
                items, trace = [], {"error": f"search failed: {type(exc).__name__}: {str(exc)[:300]}"}
            packed = pack_to_budget(
                [i[0] for i in items], [i[1] for i in items], [i[2] for i in items],
                config["budget_tokens"], config["max_results"],
            )  # fmt: skip
            kept = items[: len(packed.note_ids)]
            trace.update(
                {
                    "stop_reason": packed.stop_reason,
                    "kinds": [i[4] for i in kept],
                    "source_note_ids": [i[3] for i in kept],
                }
            )
            ms = (time.perf_counter() - began) * 1000.0
            bundle = make_bundle(
                question["question_id"], PLAN, packed.note_ids, packed.passages, packed.scores, ms, trace
            )
            # Same search, derived memories only (no quoted turns): written to <out>/memory_only/ for comparison.
            derived = [i for i in items if i[4] != "episode"]
            alt = pack_to_budget(
                [i[0] for i in derived], [i[1] for i in derived], [i[2] for i in derived],
                config["budget_tokens"], config["max_results"],
            )  # fmt: skip
            alt_trace = {k: v for k, v in trace.items() if k not in ("kinds", "source_note_ids", "stop_reason")}
            alt_trace.update(
                {
                    "stop_reason": alt.stop_reason,
                    "kinds": [i[4] for i in derived[: len(alt.note_ids)]],
                    "source_note_ids": [i[3] for i in derived[: len(alt.note_ids)]],
                }
            )
            bundle["_memory_only"] = make_bundle(
                question["question_id"], PLAN + "-memory-only", alt.note_ids, alt.passages, alt.scores, ms, alt_trace
            )
            bundles.append(bundle)
    finally:
        await _close(driver)
    info = {"history_id": history, "turns": len(notes), "questions": len(questions), "cost": cost}
    if stats.examples:
        info["writer_problem_examples"] = stats.examples
    return bundles, info


def failed_history(history: str, notes: list[Note], questions: list[dict[str, Any]], error: str):
    """Empty bundles (with the error in the trace) for every question of a history whose ingestion failed."""
    bundles = [make_bundle(q["question_id"], PLAN, [], [], [], 0.0, {"error": error}) for q in questions]
    info = {"history_id": history, "turns": len(notes), "questions": len(questions), "error": error, "cost": {}}
    return bundles, info


def checkpoint_key(
    history: str,
    turns: int,
    questions: int,
    model: str,
    encoder: str,
    config: dict[str, Any],
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """What a saved history must match to be reused instead of ingested again."""
    return {
        "history_id": history,
        "turns": turns,
        "questions": questions,
        "writer_model": model,
        "encoder": encoder,
        "store": "relate",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "budget_tokens": config["budget_tokens"],
        "max_results": config["max_results"],
    }


COST_KEYS = (
    "llm_calls", "llm_prompt_tokens", "llm_completion_tokens", "llm_seconds", "llm_cached_calls", "embedded_texts",
    "episodes_stored", "entities", "facts_extracted", "failed_episodes", "unusable_responses", "failed_llm_calls",
    "build_seconds",
)  # fmt: skip


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Graphiti on the frozen setup with cost accounting.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, help="run directory for bundles.jsonl and maintenance.json")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint of the writer model")
    parser.add_argument("--model", default=None, help="served model name (default: the endpoint's first model)")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--concurrency", type=int, default=10, help="histories ingested in parallel")
    parser.add_argument("--limit-histories", type=int, default=None)
    parser.add_argument("--limit-turns", type=int, default=None, help="only the first N turns per history (tests)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="writer output cap (Graphiti's default is 16384)")
    parser.add_argument("--temperature", type=float, default=1.0, help="writer temperature (Graphiti's default, 1.0)")
    parser.add_argument("--timeout", type=float, default=900.0, help="seconds per writer request")
    parser.add_argument("--graph-dir", default=None, help="keep each history's graph on disk here (default: in memory)")
    args = parser.parse_args(argv)

    import importlib.metadata as md

    from openai import OpenAI

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    dataset, out = Path(args.dataset), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text())
    model = args.model or OpenAI(base_url=args.base_url, api_key="EMPTY").models.list().data[0].id
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    dims = int(encoder.encode_queries(["dimension probe"]).shape[1])
    notes, questions = load_histories(dataset)
    histories = sorted(notes)[: args.limit_histories]
    for history in histories:  # a missing or malformed session date stops the run before any LLM call
        for note in notes[history][: args.limit_turns]:
            reference_time(note)
    print(
        f"{len(histories)} histories, writer {model}, encoder {encoder.name} ({dims}-d), graph store Relate", flush=True
    )
    results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    lock = threading.Lock()
    partial = out / "partial"  # one file per finished history: a job that dies mid-ingest loses only what was running
    partial.mkdir(exist_ok=True)
    writer_gone: list[str] = []

    def work(history: str) -> None:
        turns = notes[history][: args.limit_turns]
        asked = questions.get(history, [])
        key = checkpoint_key(
            history, len(turns), len(asked), model, encoder.name, config, args.max_tokens, args.temperature
        )
        saved = partial / f"{history}.json"
        reused = False
        if saved.exists():
            previous = json.loads(saved.read_text())
            reused = previous.get("key") == key
        if reused:
            bundles, info = previous["bundles"], previous["info"]
        else:
            try:
                bundles, info = asyncio.run(
                    run_history_async(history, turns, asked, args, model, encoder, dims, config, out)
                )
            except Exception as exc:  # noqa: BLE001 - no checkpoint; empty bundles keep the question set complete
                error = f"{type(exc).__name__}: {str(exc)[:500]}"
                print(f"[graphiti] {history}: HISTORY FAILED: {error}", flush=True)
                with lock:
                    if "in a row" in error:
                        writer_gone.append(error)
                    results[history] = failed_history(history, turns, asked, error)
                return
            scratch = saved.with_suffix(".tmp")
            scratch.write_text(json.dumps({"key": key, "bundles": bundles, "info": info}))
            scratch.replace(saved)
        with lock:
            results[history] = (bundles, info)
            cost = info["cost"]
            print(
                f"{time.strftime('%H:%M:%S')} {history}: {info['turns']} turns, {cost['llm_calls']:.0f} LLM calls, "
                f"{cost['llm_prompt_tokens'] + cost['llm_completion_tokens']:.0f} LLM tokens, "
                f"{cost['entities']} entities, {cost['facts_extracted']} facts, {cost['failed_episodes']} failed "
                f"episodes, {cost['unusable_responses']} unusable responses, {cost['build_seconds']:.0f}s"
                + (" (reused from checkpoint)" if reused else ""),
                flush=True,
            )

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, histories))
    wall = time.perf_counter() - began
    if writer_gone:  # no bundles.jsonl: finished histories are checkpointed, so a rerun resumes from them
        raise SystemExit(f"writer unreachable, stopping without writing bundles: {writer_gone[0]}")

    main_rows, memory_only = [], []
    for history in histories:
        for bundle in results[history][0]:
            bundle = dict(bundle)
            alt = bundle.pop("_memory_only", None)
            main_rows.append(bundle)
            memory_only.append(
                alt or make_bundle(bundle["question_id"], PLAN + "-memory-only", [], [], [], 0.0, dict(bundle["trace"]))
            )
    write_jsonl(out / "bundles.jsonl", main_rows)
    (out / "memory_only").mkdir(exist_ok=True)
    write_jsonl(out / "memory_only" / "bundles.jsonl", memory_only)
    infos = [results[h][1] for h in histories]
    done = [info for info in infos if "error" not in info]
    turns = sum(info["turns"] for info in done)
    total = {name: sum(info["cost"].get(name, 0) for info in done) for name in COST_KEYS}
    report = {
        "system": "Graphiti (open-source graphiti-core library, Zep's temporal knowledge graph)",
        "dataset": dataset.name,
        "writer_model": model,
        "encoder": encoder.name,
        "graph_store": "relate (embedded, " + ("on disk" if args.graph_dir else "in memory") + ")",
        "search_recipe": "COMBINED_HYBRID_SEARCH_RRF without communities, limit "
        f"{config['max_results']}; episodes and facts interleaved by rank, then entity summaries",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "histories": len(histories),
        "failed_histories": [info["history_id"] for info in infos if "error" in info],
        "turns": turns,
        "questions": sum(info["questions"] for info in infos),
        "wall_seconds": wall,
        "total": total,
        "per_turn": per_turn(total, turns),
        "per_history": infos,
    }
    for package in ("graphiti-core", "relate-db"):
        try:
            report[package.replace("-", "_") + "_version"] = md.version(package)
        except Exception:  # noqa: BLE001
            report[package.replace("-", "_") + "_version"] = None
    (out / "maintenance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"turns": turns, "wall_seconds": round(wall, 1), **report["per_turn"]}, indent=2), flush=True)
    return report
