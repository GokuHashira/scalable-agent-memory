"""Zep/Graphiti on the frozen setup: graphiti-core builds a temporal knowledge graph per history with the
project's Qwen3-Embedding-0.6B encoder and a counted Qwen3-8B writer, then its hybrid search produces evidence
bundles in the shared contract. Mirrors mem0_frozen.py: one bundle per question for ALL questions, under the
2,048-token / 20-result budget, plus maintenance.json with cost per ingested turn. No reader, no judge.

Built per the Dec 2 frozen-setup requests (items 2-7), implementing the pending Graphiti adapter.
Deviations recorded for review:
  * graphiti-core 0.31.2 (the version available in our environment), not the 0.32.1 the runbook pins; the Kuzu/FTS
    work-arounds below are specific to 0.31.2.
  * Graphiti's three result lists (edges=facts, episodes=turns, nodes=entities) are merged into ONE ranked
    list by round-robin over rank (facts, episodes, entities), fixed in advance, then packed.
  * note_ids: episode results carry the real turn id (episode name = "<hid>:<session_id>:<turn_idx>"); facts
    use their source episode's turn id when resolvable, else "<hid>:fact:<uuid8>"; entity summaries use
    "<hid>:entity:<uuid8>" (graphiti nodes do not carry a single source turn). passages: turn text as-is for
    episodes; facts and entity summaries prefixed "[memory] ".
  * search query is embedded with the project query instruction prefix; stored text with passage encoding.

Run (one node, a slice of histories), writer served separately on --base-url; from the repo root:
  PYTHONPATH=src HF_HOME=... EMBEDDING_DIM=1024 python experiments/graphiti_locomo/graphiti_kuzu_frozen.py \
      --dataset data/locomo --out runs/graphiti-locomo-t1 --base-url http://127.0.0.1:8000/v1 \
      --model Qwen/Qwen3-8B --histories conv-26,conv-30,conv-41,conv-42,conv-43 --concurrency 5
Then assemble all partials with --merge-only (after every history's partial exists).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ.setdefault("EMBEDDING_DIM", "1024")  # graphiti reads this for its vector columns
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

from mem27.baselines.common import (  # noqa: E402
    CountingEncoder,
    load_histories,
    make_bundle,
    per_turn,
    turn_text,
)
from mem27.retrieval.base import pack_to_budget  # noqa: E402
from mem27.retrieval.encoder import make_encoder  # noqa: E402
from mem27.schema import Note, write_jsonl  # noqa: E402

import yaml  # noqa: E402

PLAN = "graphiti"
MEMORY_MARK = "[memory] "

logging.basicConfig(level=logging.WARNING)
for noisy in ("graphiti_core", "httpx", "kuzu", "sentence_transformers", "openai"):
    logging.getLogger(noisy).setLevel(logging.ERROR)


# --------------------------------------------------------------------------------------------------------------
# graphiti-core clients (frozen): Qwen3-Embedding-0.6B via the project encoder, counted Qwen3-8B writer.
# --------------------------------------------------------------------------------------------------------------
from graphiti_core import Graphiti  # noqa: E402
from graphiti_core.cross_encoder.client import CrossEncoderClient  # noqa: E402
from graphiti_core.driver.driver import GraphProvider  # noqa: E402
from graphiti_core.driver.kuzu_driver import KuzuDriver  # noqa: E402
from graphiti_core.embedder.client import EmbedderClient  # noqa: E402
from graphiti_core.graph_queries import get_fulltext_indices  # noqa: E402
from graphiti_core.llm_client.config import DEFAULT_MAX_TOKENS, LLMConfig, ModelSize  # noqa: E402
from graphiti_core.llm_client.errors import EmptyResponseError, RateLimitError  # noqa: E402
from graphiti_core.llm_client.openai_generic_client import DEFAULT_MODEL, OpenAIGenericClient  # noqa: E402
from graphiti_core.nodes import EpisodeType  # noqa: E402
from graphiti_core.prompts.models import Message  # noqa: E402
from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF  # noqa: E402

import openai  # noqa: E402

FTS_TABLES = [
    ("Episodic", "episode_content"),
    ("Entity", "node_name_and_summary"),
    ("Community", "community_name"),
    ("RelatesToNode_", "edge_name_and_fact"),
]


class FrozenEmbedder(EmbedderClient):
    """graphiti embedder backed by the project's Qwen3-Embedding-0.6B encoder.

    create_batch / passage-style create() -> encode_passages (stored node/edge/episode text, ingest).
    single-string create() -> encode_queries (the search query gets the project instruction prefix).
    The underlying encoder is a shared CountingEncoder (GPU-serialised); this instance counts the texts it
    embeds so each history gets its own figure.
    """

    def __init__(self, encoder: CountingEncoder):
        self.encoder = encoder
        self.texts = 0

    def _passages(self, texts: list[str]) -> list[list[float]]:
        self.texts += len(texts)
        return np.asarray(self.encoder.encode_passages([str(t) for t in texts]), dtype=float).tolist()

    def _queries(self, texts: list[str]) -> list[list[float]]:
        self.texts += len(texts)
        return np.asarray(self.encoder.encode_queries([str(t) for t in texts]), dtype=float).tolist()

    async def create(self, input_data):  # type: ignore[override]
        if isinstance(input_data, str):
            return (await asyncio.to_thread(self._queries, [input_data]))[0]
        texts = [str(t) for t in list(input_data)]
        return (await asyncio.to_thread(self._passages, texts))[0]

    async def create_batch(self, input_data_list: list[str]) -> list[list[float]]:
        if not input_data_list:
            return []
        return await asyncio.to_thread(self._passages, list(input_data_list))


class FrozenReranker(CrossEncoderClient):
    """Cosine reranker over the frozen embedder (no extra LLM calls, no extra model download)."""

    def __init__(self, embedder: FrozenEmbedder):
        self.embedder = embedder

    async def rank(self, query: str, passages: list[str]) -> list[tuple[str, float]]:
        if not passages:
            return []
        qv = np.asarray((await self.embedder.create(query)))
        pvs = await self.embedder.create_batch(list(passages))
        scored = [(p, float(np.dot(qv, np.asarray(v)))) for p, v in zip(passages, pvs, strict=True)]
        return sorted(scored, key=lambda x: x[1], reverse=True)


class CountingLLMClient(OpenAIGenericClient):
    """Qwen3-8B writer through graphiti, counting calls and prompt/completion tokens, thinking OFF, temp 1.0.

    Uses vLLM guided_json for schema calls (fast, valid JSON) and json_object otherwise; clamps every
    completion to `completion_cap` so prompt+completion stays inside the served context window.
    """

    def __init__(self, config: LLMConfig, max_tokens: int = 2048):
        super().__init__(config=config, max_tokens=max_tokens, structured_output_mode="json_object")
        self.completion_cap = max_tokens
        # Graphiti's default writer temperature. At temp 0, Qwen3-8B loops on one fact until the
        # completion cap and graphiti's retries repeat the identical loop (G's review, Dec 5: 2/20
        # turns failed that way). 1.0 breaks the loop; turns_failed is still reported in maintenance.json.
        self.temperature = 1.0
        self.n_calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.seconds = 0.0

    async def generate_response(self, *args, **kwargs):  # type: ignore[override]
        self.n_calls += 1
        return await super().generate_response(*args, **kwargs)

    async def _generate_response(  # type: ignore[override]
        self,
        messages: list[Message],
        response_model=None,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        model_size: ModelSize = ModelSize.medium,
        *,
        model: str | None = None,
    ) -> dict[str, Any]:
        max_tokens = min(max_tokens, self.completion_cap)
        openai_messages = []
        for m in messages:
            m.content = self._clean_input(m.content)
            if m.role in ("user", "system"):
                openai_messages.append({"role": m.role, "content": m.content})
        extra_body: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": False}}
        kwargs: dict[str, Any] = {}
        if response_model is not None:
            extra_body["guided_json"] = response_model.model_json_schema()
        else:
            kwargs["response_format"] = {"type": "json_object"}
        kwargs["extra_body"] = extra_body
        began = time.perf_counter()
        try:
            response = await self.client.chat.completions.create(
                model=model or self.model or DEFAULT_MODEL,
                messages=openai_messages,
                temperature=self.temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        except openai.RateLimitError as e:
            raise RateLimitError from e
        usage = getattr(response, "usage", None)
        self.prompt_tokens += getattr(usage, "prompt_tokens", 0) or 0
        self.completion_tokens += getattr(usage, "completion_tokens", 0) or 0
        self.seconds += time.perf_counter() - began
        result = response.choices[0].message.content or ""
        if not result:
            raise EmptyResponseError("LLM returned an empty response")
        return json.loads(self._strip_code_fences(result))


# --------------------------------------------------------------------------------------------------------------
# Kuzu / FTS work-arounds for graphiti-core 0.31.2 (see graphiti/run_graphiti.py on slice-k-planner).
# --------------------------------------------------------------------------------------------------------------
async def _kuzu_exec(driver: KuzuDriver, stmt: str) -> None:
    await driver.client.execute(stmt)


async def ensure_fts_loaded(driver: KuzuDriver) -> None:
    for stmt in ("INSTALL fts;", "LOAD fts;"):
        try:
            await _kuzu_exec(driver, stmt)
        except Exception:  # noqa: BLE001
            pass


async def create_fts_indices(driver: KuzuDriver) -> None:
    for stmt in get_fulltext_indices(GraphProvider.KUZU):
        try:
            await _kuzu_exec(driver, stmt)
        except Exception:  # noqa: BLE001
            pass


async def rebuild_fts_indices(driver: KuzuDriver) -> None:
    for table, name in FTS_TABLES:
        try:
            await _kuzu_exec(driver, f"CALL DROP_FTS_INDEX('{table}', '{name}');")
        except Exception:  # noqa: BLE001
            pass
    await create_fts_indices(driver)


def ref_time(ts: str) -> datetime:
    """Real session date as a tz-aware datetime; fail loudly on an unparseable timestamp (requests item 3)."""
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# --------------------------------------------------------------------------------------------------------------
# Per-history ingest + search.
# --------------------------------------------------------------------------------------------------------------
def _round_robin(lists: list[list[tuple[str, str, float]]]) -> tuple[list[str], list[str], list[float]]:
    """Interleave ranked (note_id, passage, score) lists by rank; drop duplicate passages; re-score by position."""
    note_ids: list[str] = []
    passages: list[str] = []
    seen: set[str] = set()
    i = 0
    while any(i < len(lst) for lst in lists):
        for lst in lists:
            if i < len(lst):
                nid, passage, _ = lst[i]
                if passage in seen:
                    continue
                seen.add(passage)
                note_ids.append(nid)
                passages.append(passage)
        i += 1
    scores = [1.0 / (pos + 1) for pos in range(len(note_ids))]
    return note_ids, passages, scores


async def run_history(
    history: str,
    notes: list[Note],
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
    model: str,
    encoder: CountingEncoder,
    budget: int,
    max_results: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    embedder = FrozenEmbedder(encoder)
    reranker = FrozenReranker(embedder)
    llm = CountingLLMClient(LLMConfig(api_key="EMPTY", model=model, base_url=args.base_url, max_tokens=2048), 2048)
    driver = KuzuDriver(db=":memory:")
    driver._database = None  # 0.31.2 reads _database directly on first add_episode
    graphiti = Graphiti(llm_client=llm, embedder=embedder, cross_encoder=reranker, graph_driver=driver)

    attempted = failed = 0
    uuid_to_turn: dict[str, str] = {}
    began = time.perf_counter()
    ingest_errors: list[str] = []
    try:
        await graphiti.build_indices_and_constraints()
        await ensure_fts_loaded(driver)
        await create_fts_indices(driver)
        for note in notes:
            attempted += 1
            body = turn_text(note)
            if args.text_cap and len(body) > args.text_cap:
                body = body[: args.text_cap] + " ..."
            try:
                res = await graphiti.add_episode(
                    name=note.note_id,
                    episode_body=body,
                    source_description="LoCoMo conversation turn",
                    reference_time=ref_time(note.ts),
                    source=EpisodeType.message,
                    group_id=history,
                )
                ep = getattr(res, "episode", None)
                if ep is not None and getattr(ep, "uuid", None):
                    uuid_to_turn[ep.uuid] = note.note_id
            except Exception as exc:  # noqa: BLE001 - count and continue; a turn never kills the history
                failed += 1
                if len(ingest_errors) < 5:
                    ingest_errors.append(f"{note.note_id}: {type(exc).__name__}: {str(exc)[:160]}")
        await rebuild_fts_indices(driver)
        build_seconds = time.perf_counter() - began

        bundles: list[dict[str, Any]] = []
        raws: list[dict[str, Any]] = []
        for q in questions:
            t0 = time.perf_counter()
            search_error = None
            facts: list[tuple[str, str, float]] = []
            episodes: list[tuple[str, str, float]] = []
            entities: list[tuple[str, str, float]] = []
            try:
                cfg = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
                cfg.limit = max_results
                sr = await graphiti._search(q["question"], config=cfg, group_ids=[history])
                for e in sr.edges:
                    src = next((uuid_to_turn[u] for u in (getattr(e, "episodes", None) or []) if u in uuid_to_turn), None)
                    nid = src or f"{history}:fact:{str(getattr(e, 'uuid', ''))[:8]}"
                    facts.append((nid, MEMORY_MARK + (e.fact or "").strip(), 0.0))
                for ep in sr.episodes:
                    nid = getattr(ep, "name", None) or f"{history}:ep:{str(getattr(ep, 'uuid', ''))[:8]}"
                    episodes.append((nid, (ep.content or "").strip(), 0.0))
                for n in sr.nodes:
                    nid = f"{history}:entity:{str(getattr(n, 'uuid', ''))[:8]}"
                    text = f"{n.name}: {n.summary}".strip() if getattr(n, "summary", None) else (n.name or "").strip()
                    entities.append((nid, MEMORY_MARK + text, 0.0))
            except Exception as exc:  # noqa: BLE001
                search_error = f"{type(exc).__name__}: {str(exc)[:200]}"
            nids, passages, scores = _round_robin([facts, episodes, entities])
            packed = pack_to_budget(nids, passages, scores, budget, max_results)
            bundles.append(
                make_bundle(
                    q["question_id"],
                    PLAN,
                    packed.note_ids,
                    packed.passages,
                    packed.scores,
                    (time.perf_counter() - t0) * 1000.0,
                    {
                        "search_error": search_error,
                        "n_facts": len(facts),
                        "n_episodes": len(episodes),
                        "n_entities": len(entities),
                        "merge": "round_robin(facts,episodes,entities)",
                        "stop_reason": packed.stop_reason,
                    },
                )
            )
            raws.append(
                {
                    "question_id": q["question_id"],
                    "history_id": history,
                    "search_error": search_error,
                    "facts": [{"note_id": a, "passage": b} for a, b, _ in facts],
                    "episodes": [{"note_id": a, "passage": b} for a, b, _ in episodes],
                    "entities": [{"note_id": a, "passage": b} for a, b, _ in entities],
                }
            )
    finally:
        try:
            await graphiti.close()
        except Exception:  # noqa: BLE001
            pass

    cost = {
        "llm_calls": float(llm.n_calls),
        "llm_prompt_tokens": float(llm.prompt_tokens),
        "llm_completion_tokens": float(llm.completion_tokens),
        "llm_seconds": float(llm.seconds),
        "embedded_texts": float(embedder.texts),
    }
    info = {
        "history_id": history,
        "turns": len(notes),
        "turns_attempted": attempted,
        "turns_failed": failed,
        "questions": len(questions),
        "build_seconds": build_seconds,
        "ingest_errors": ingest_errors,
        "cost": cost,
    }
    return bundles, raws, info


def checkpoint_key(history: str, turns: int, questions: int, model: str, encoder: str, budget: int, mr: int):
    return {
        "history_id": history, "turns": turns, "questions": questions,
        "writer_model": model, "encoder": encoder, "budget_tokens": budget, "max_results": mr, "v": 2,
    }


async def _run(args: argparse.Namespace) -> None:
    from openai import OpenAI

    dataset, out = Path(args.dataset), Path(args.out)
    (out / "partial").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text())
    budget, max_results = int(config["budget_tokens"]), int(config["max_results"])
    model = args.model or OpenAI(base_url=args.base_url, api_key="EMPTY").models.list().data[0].id
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    dims = int(encoder.encode_queries(["dimension probe"]).shape[1])
    print(f"writer {model}, encoder {encoder.name} ({dims}-d), budget {budget}, max_results {max_results}", flush=True)

    notes, questions = load_histories(dataset)
    histories = sorted(notes)
    if args.histories:
        want = {h.strip() for h in args.histories.split(",") if h.strip()}
        histories = [h for h in histories if h in want]
    histories = histories[: args.limit_histories]
    print(f"this node runs {len(histories)} histories: {histories}", flush=True)

    sem = asyncio.Semaphore(args.concurrency)
    lock = threading.Lock()

    async def work(history: str) -> None:
        turns = notes[history][: args.limit_turns]
        asked = questions.get(history, [])
        key = checkpoint_key(history, len(turns), len(asked), model, encoder.name, budget, max_results)
        saved = out / "partial" / f"{history}.json"
        if saved.exists() and json.loads(saved.read_text()).get("key") == key:
            with lock:
                print(f"{time.strftime('%H:%M:%S')} {history}: reused from checkpoint", flush=True)
            return
        async with sem:
            bundles, raws, info = await run_history(history, turns, asked, args, model, encoder, budget, max_results)
        tmp = saved.with_suffix(".tmp")
        tmp.write_text(json.dumps({"key": key, "bundles": bundles, "info": info}))
        tmp.replace(saved)
        write_jsonl(out / "raw" / f"{history}.jsonl", raws)
        with lock:
            c = info["cost"]
            print(
                f"{time.strftime('%H:%M:%S')} {history}: {info['turns_attempted']} turns "
                f"({info['turns_failed']} failed), {c['llm_calls']:.0f} LLM calls, "
                f"{c['llm_prompt_tokens'] + c['llm_completion_tokens']:.0f} LLM tokens, "
                f"{c['embedded_texts']:.0f} embeds, {info['build_seconds']:.0f}s",
                flush=True,
            )

    await asyncio.gather(*(work(h) for h in histories))
    print("node done", flush=True)


def merge(args: argparse.Namespace) -> None:
    """Assemble bundles.jsonl (all questions, dataset order) + maintenance.json from every history's partial."""
    dataset, out = Path(args.dataset), Path(args.out)
    notes, questions = load_histories(dataset)
    histories = sorted(notes)
    infos, by_q = [], {}
    missing = []
    for h in histories:
        saved = out / "partial" / f"{h}.json"
        if not saved.exists():
            missing.append(h)
            continue
        data = json.loads(saved.read_text())
        infos.append(data["info"])
        for b in data["bundles"]:
            by_q[b["question_id"]] = b
    if missing:
        print(f"WARNING: missing partials for {missing}; their questions get empty bundles with an error trace")
    ordered = []
    for h in histories:
        for q in questions.get(h, []):
            qid = q["question_id"]
            ordered.append(
                by_q.get(qid)
                or make_bundle(qid, PLAN, [], [], [], 0.0, {"search_error": "history_not_run", "history_id": h})
            )
    n = write_jsonl(out / "bundles.jsonl", ordered)
    turns = sum(i["turns_attempted"] for i in infos) if infos else 0
    fields = ["llm_calls", "llm_prompt_tokens", "llm_completion_tokens", "llm_seconds", "embedded_texts"]
    total = {f: sum(i["cost"][f] for i in infos) for f in fields} if infos else dict.fromkeys(fields, 0.0)
    report = {
        "system": "Zep/Graphiti (graphiti-core)", "dataset": dataset.name, "plan": PLAN,
        "writer_model": args.model, "encoder": "Qwen/Qwen3-Embedding-0.6B",
        "graphiti_core": _pkg_version("graphiti-core"),
        "histories_done": len(infos), "histories_missing": missing,
        "turns_attempted": turns,
        "turns_failed": sum(i["turns_failed"] for i in infos) if infos else 0,
        "questions": n,
        "total": total,
        "per_turn": per_turn(total, turns),
        "per_history": infos,
    }
    (out / "maintenance.json").write_text(json.dumps(report, indent=2))
    print(f"wrote {n} bundles and maintenance.json to {out}")
    print(json.dumps({"questions": n, "turns": turns, **report["per_turn"]}, indent=2))


def _pkg_version(name: str) -> str | None:
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:  # noqa: BLE001
        return None


def main() -> None:
    p = argparse.ArgumentParser(description="Graphiti on the frozen setup.")
    p.add_argument("--dataset", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--model", default="Qwen/Qwen3-8B")
    p.add_argument("--encoder", default="model", choices=["model", "stub"])
    p.add_argument("--config", default="configs/retrieval.yaml")
    p.add_argument("--concurrency", type=int, default=5, help="histories ingested in parallel on this node")
    p.add_argument("--histories", default=None, help="comma-separated history ids for this node (default: all)")
    p.add_argument("--limit-histories", type=int, default=None)
    p.add_argument("--limit-turns", type=int, default=None, help="first N turns per history (smoke test)")
    p.add_argument("--text-cap", type=int, default=0, help="max chars per episode body (0 = no cap)")
    p.add_argument("--merge-only", action="store_true", help="assemble bundles.jsonl + maintenance.json from partials")
    args = p.parse_args()
    if args.merge_only:
        merge(args)
    else:
        asyncio.run(_run(args))


if __name__ == "__main__":
    main()
