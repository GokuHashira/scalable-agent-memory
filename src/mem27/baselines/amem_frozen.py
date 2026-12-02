"""A-Mem (Xu et al., 2025, "A-MEM: Agentic Memory for LLM Agents") on the frozen setup: the authors' code with
the project's embedder, a counted writer LLM, whole histories, and evidence bundles in the shared contract.

Which A-Mem (`--impl`)
  The authors publish two code bases, and they do not behave the same, so the choice is explicit:
  * `paper`    `memory_layer.py` from github.com/WujiangXu/AgenticMemory, the code behind the paper's LoCoMo
               results. Per added turn: one LLM call builds the note (keywords, context, tags), the note is
               embedded to find its 5 nearest notes, one LLM call decides on evolution (links from the new note
               to those neighbours, new context and tags for the neighbours), and the note is embedded again
               together with its attributes and stored. It is a single file, not a package; it is loaded from
               `--paper-src` (default: $AMEM_PAPER_SRC, else <environment>/amem_paper).
  * `library`  the `agentic_memory` package from github.com/agiresearch/A-mem, as shipped. Its `add_note` makes
               only the evolution call: it never builds keywords/context/tags (`analyze_content` exists but is
               not called), embeds the bare content, stores the links the LLM suggests without resolving them,
               and applies neighbour updates to the first notes of the history rather than to the neighbours.
               `--note-construction` calls the library's own `analyze_content` before each add and passes the
               result in, which restores the paper's first step but not the rest.

What is substituted (nothing else in A-Mem is changed; its prompts, request code and control flow run as is)
  * Embedder: the project's frozen encoder instead of all-MiniLM-L6-v2. `paper`: an object with the interface of
    A-Mem's `SimpleEmbeddingRetriever` (cosine over a matrix, as there). `library`: A-Mem's `ChromaRetriever`
    on an in-memory ChromaDB collection per history, given our embedding function. While a history is being
    ingested every text (the new note used as a neighbour query, and the stored note) is encoded as a passage;
    questions are encoded as queries.
  * Writer: A-Mem's `OpenAIController` with its client replaced by one for `--base-url`, wrapped so every call
    and token is counted and the per-model request settings apply. A-Mem's own request is kept (system message
    "You must respond with a JSON object.", a JSON-schema `response_format`, max_tokens 1000, temperature 0.7
    unless `--temperature` is given).
  * A-Mem's debugging prints of every prompt and reply are silenced.

Ingestion: every turn is added on its own, in conversation order, as `"[<session date>] <speaker>: <text>"`,
with the session date as A-Mem's note time and the turn's note id as the A-Mem note id. A-Mem keeps one note
per turn, so every retrieved note is traceable to exactly one source turn.

Retrieval (no LLM): `paper` follows `find_related_memories_raw`, which is what the paper's agent retrieves
with: the top-k notes, each followed by the notes it links to. `library` uses `search_agentic`. The paper's
agent first asks an LLM for keywords of the question and retrieves with those; here the question itself is the
query, like every other system on the frozen setup. Passages are A-Mem's notes (content plus the generated
context, keywords and tags), marked "[memory]", packed under the shared budget.

Cost per ingested turn: LLM calls, prompt and completion tokens, texts embedded, notes stored, links added,
neighbour notes rewritten, evolutions, and seconds. Failures are counted, never dropped: `failed_adds` (a turn
that did not become a note), `llm_errors` (requests that raised), `unusable_replies` (replies A-Mem could not
parse; it then keeps default attributes or skips evolution for that note).

Run it with the interpreter of the environment that has A-Mem installed (scratch.cmsc848n/envs/amem):

  PYTHONPATH=src:. envs/amem/bin/python scripts/run_amem_frozen.py --dataset data/locomo --impl paper \\
      --base-url http://127.0.0.1:8001/v1 --out runs/amem-locomo
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# Both must be set before the libraries are imported: litellm otherwise fetches a price table from GitHub at
# import, and ChromaDB reports usage to a telemetry service.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from mem27.baselines.common import (  # noqa: E402
    CountingClient,
    CountingEncoder,
    Usage,
    load_histories,
    make_bundle,
    per_turn,
    turn_text,
)
from mem27.baselines.mem0_frozen import MEMORY_MARK  # noqa: E402
from mem27.retrieval.base import pack_to_budget  # noqa: E402
from mem27.retrieval.encoder import make_encoder  # noqa: E402
from mem27.schema import Note, write_jsonl  # noqa: E402

PLAN = "amem"
DIRECT_PLAN = "amem_direct"  # the same memory, direct hits only: no notes added by following links
PAPER_REPO = "https://github.com/WujiangXu/AgenticMemory"
LIBRARY_REPO = "https://github.com/agiresearch/A-mem"
COUNTERS = ("analysis_calls", "evolution_calls", "llm_errors", "unusable_replies", "embedded_texts")

_HERE = threading.local()  # the history being built by the calling thread; read by the objects A-Mem creates
_LOAD_LOCK = threading.Lock()
_MODULES: dict[str, Any] = {}


class HistoryContext:
    """What A-Mem's own constructors need for one history: the encoder, the writer client and the counters."""

    def __init__(self, history: str, encoder: CountingEncoder, client: Any, model: str, temperature: float | None):
        self.history, self.encoder, self.client, self.model = history, encoder, client, model
        self.temperature = temperature
        self.querying = False  # False while ingesting (texts are passages), True for the questions (queries)
        self.counts: dict[str, int] = dict.fromkeys(COUNTERS, 0)
        self.collection: str | None = None

    def embed(self, texts: list[str]) -> np.ndarray:
        if self.querying:
            return self.encoder.encode_queries(list(texts))
        self.counts["embedded_texts"] += len(texts)
        return self.encoder.encode_passages(list(texts))


def fake_writer(messages: list[dict[str, Any]]) -> str:
    """A stand-in writer for tests without a model: answers A-Mem's two prompts with JSON of the right shape.

    Note construction gets keywords, a context and tags taken from the turn; evolution links the new note to its
    nearest neighbour and gives every shown neighbour a new context and tags.
    """
    prompt = str(messages[-1]["content"])
    if "memory evolution agent" not in prompt:
        words = re.findall(r"[A-Za-z]{4,}", prompt.rsplit("Content for analysis:", 1)[-1])
        return json.dumps(
            {"keywords": words[:3], "context": "A turn about " + " ".join(words[:4]), "tags": ["conversation", "fake"]}
        )
    shown = re.findall(r"memory index:\s*(\d+)", prompt)
    return json.dumps(
        {
            "should_evolve": bool(shown),
            "actions": ["strengthen", "update_neighbor"] if shown else [],
            "suggested_connections": [int(shown[0])] if shown else [],
            "tags_to_update": ["linked", "fake"] if shown else [],
            "new_context_neighborhood": [f"evolved context of neighbour {i}" for i in shown],
            "new_tags_neighborhood": [["evolved", f"neighbour{i}"] for i in shown],
        }
    )


def _quiet(*args: Any, **kwargs: Any) -> None:
    """Replaces `print` inside A-Mem's modules, which print every prompt and reply."""


def _as_object(reply: Any, lenient: bool) -> Any:
    """The JSON value A-Mem will get out of a reply, or None if it cannot parse it."""
    if not isinstance(reply, str):
        return None
    text = reply
    if lenient:  # the paper code strips code fences and text around the object; the library does not
        text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE).strip()
        if not text.startswith("{") or not text.endswith("}"):
            text = text[text.find("{") : text.rfind("}") + 1]
    try:
        return json.loads(text)
    except ValueError:
        return None


class AuditedLLM:
    """A-Mem's own LLM controller, with failures counted before A-Mem swallows them."""

    def __init__(self, inner: Any, context: HistoryContext, lenient: bool):
        self._inner, self._context, self._lenient = inner, context, lenient

    def get_completion(self, prompt: str, response_format: dict | None = None, temperature: float = 0.7) -> str:
        counts = self._context.counts
        schema = ((response_format or {}).get("json_schema") or {}).get("schema") or {}
        evolution = "should_evolve" in (schema.get("properties") or {})
        counts["evolution_calls" if evolution else "analysis_calls"] += 1
        if self._context.temperature is not None:
            temperature = self._context.temperature
        try:
            reply = self._inner.get_completion(prompt, response_format, temperature)
        except Exception:
            counts["llm_errors"] += 1
            raise
        parsed = _as_object(reply, self._lenient)
        if not isinstance(parsed, dict) or (evolution and "should_evolve" not in parsed):
            counts["unusable_replies"] += 1
        return reply


def _controller(controller_class: type, openai_class: type, lenient: bool) -> Any:
    """Stands in for A-Mem's `LLMController(...)`: its OpenAI controller, pointed at the writer endpoint."""
    context: HistoryContext = _HERE.context
    llm = object.__new__(openai_class)  # its constructor insists on an OpenAI cloud key
    llm.model, llm.client = context.model, context.client
    controller = object.__new__(controller_class)
    controller.llm = AuditedLLM(llm, context, lenient)
    return controller


class FrozenPaperRetriever:
    """The project's encoder behind the interface of the paper code's `SimpleEmbeddingRetriever`.

    Same behaviour as the original (cosine similarity over all stored documents, document i belongs to note i),
    with the embedding model replaced.
    """

    def __init__(self, model_name: str | None = None):
        self.context: HistoryContext = _HERE.context
        self.corpus: list[str] = []
        self.embeddings: np.ndarray | None = None
        self.last_scores: dict[int, float] = {}

    def add_documents(self, documents: list[str]) -> None:
        vectors = self.context.embed(documents)
        self.embeddings = vectors if self.embeddings is None else np.vstack([self.embeddings, vectors])
        self.corpus.extend(documents)

    def search(self, query: str, k: int = 5) -> Any:
        if not self.corpus:
            return []
        similarities = self.embeddings @ self.context.embed([query])[0]
        top = np.argsort(similarities)[-k:][::-1]
        self.last_scores = {int(i): float(similarities[i]) for i in top}
        return top

    def update_document(self, idx: int, document: str) -> None:
        self.corpus[idx] = document
        self.embeddings[idx] = self.context.embed([document])[0]


def _chroma_client() -> Any:
    import chromadb
    from chromadb.config import Settings

    # allow_reset=False: A-Mem's constructor tries to reset the whole (process-wide) database, which would wipe
    # the histories being built in other threads; the refusal is caught and logged by A-Mem itself.
    return chromadb.Client(Settings(allow_reset=False, anonymized_telemetry=False))


def _library_retriever_class(retrievers: Any) -> type:
    from chromadb import Documents, EmbeddingFunction, Embeddings

    class FrozenEmbeddingFunction(EmbeddingFunction):
        """The project's encoder as a ChromaDB embedding function."""

        def __init__(self, context: HistoryContext | None = None):
            self._context = context

        def __call__(self, input: Documents) -> Embeddings:  # noqa: A002 - ChromaDB's parameter name
            return [np.asarray(row, dtype=np.float32) for row in self._context.embed(list(input))]

        @staticmethod
        def name() -> str:
            return "mem27-frozen-encoder"

        def get_config(self) -> dict[str, Any]:
            return {}

        @staticmethod
        def build_from_config(config: dict[str, Any]) -> Any:
            raise NotImplementedError("the frozen encoder is attached in process and cannot be rebuilt from config")

    class FrozenChromaRetriever(retrievers.ChromaRetriever):
        """A-Mem's `ChromaRetriever` with our embedding function and one collection per history.

        Only the constructor differs: adding, deleting and searching are A-Mem's own code.
        """

        def __init__(self, collection_name: str = "memories", model_name: str | None = None):
            context: HistoryContext = _HERE.context
            self.client = _chroma_client()
            self.embedding_function = FrozenEmbeddingFunction(context)
            self.collection = self.client.get_or_create_collection(
                name=context.collection, embedding_function=self.embedding_function
            )

    return FrozenChromaRetriever


def _commit_of(source: Path) -> str | None:
    marker = source / "COMMIT"
    if marker.exists():
        return marker.read_text().strip() or None
    head = source / ".git" / "HEAD"
    if head.exists():
        ref = head.read_text().strip()
        if ref.startswith("ref: ") and (source / ".git" / ref[5:]).exists():
            return (source / ".git" / ref[5:]).read_text().strip()
        return ref
    return None


def load_amem(impl: str, paper_src: str | None = None) -> tuple[Any, dict[str, Any]]:
    """Imports one A-Mem implementation with the substitutions in place; returns its module and what it is."""
    with _LOAD_LOCK:
        if impl in _MODULES:
            return _MODULES[impl]
        if impl == "paper":
            source = Path(paper_src or os.environ.get("AMEM_PAPER_SRC") or Path(sys.prefix) / "amem_paper")
            if not (source / "memory_layer.py").exists():
                raise ImportError(f"A-Mem paper code not found: {source}/memory_layer.py (see --paper-src)")
            spec = importlib.util.spec_from_file_location("amem_paper_memory_layer", source / "memory_layer.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
            module.SimpleEmbeddingRetriever = FrozenPaperRetriever
            classes = (module.LLMController, module.OpenAIController)
            module.LLMController = lambda *args, **kwargs: _controller(*classes, lenient=True)
            info = {"implementation": "paper", "repo": PAPER_REPO, "commit": _commit_of(source), "source": str(source)}
            info["version"] = f"memory_layer.MEMORY_VERSION={getattr(module, 'MEMORY_VERSION', None)}"
        elif impl == "library":
            import importlib.metadata as md

            from agentic_memory import llm_controller, retrievers
            from agentic_memory import memory_system as module

            module.ChromaRetriever = _library_retriever_class(retrievers)
            classes = (llm_controller.LLMController, llm_controller.OpenAIController)
            module.LLMController = lambda *args, **kwargs: _controller(*classes, lenient=False)
            info = {"implementation": "library", "repo": LIBRARY_REPO, "commit": None, "version": None}
            try:
                distribution = md.distribution("agentic-memory")
                info["version"] = distribution.version
                origin = json.loads(distribution.read_text("direct_url.json") or "{}")
                info["commit"] = (origin.get("vcs_info") or {}).get("commit_id")
            except Exception:  # noqa: BLE001 - version details are informative only
                pass
        else:
            raise ValueError(f"unknown implementation {impl!r}; expected 'paper' or 'library'")
        module.print = _quiet
        _MODULES[impl] = (module, info)
        return _MODULES[impl]


def note_passage(note: Any) -> str:
    """One A-Mem note as evidence: its content, then the attributes A-Mem generated for it."""
    parts = []
    context = note.context if isinstance(note.context, str) else " ".join(map(str, note.context or []))
    if context and context != "General":
        parts.append(f"context: {context}")
    for label, values in (("keywords", note.keywords), ("tags", note.tags)):
        values = [values] if isinstance(values, str) else list(values or [])
        if values:
            parts.append(f"{label}: {', '.join(map(str, values))}")
    return MEMORY_MARK + note.content + (f" ({'; '.join(parts)})" if parts else "")


def retrieve(system: Any, module: Any, impl: str, question: str, k: int) -> list[tuple[str, float, bool]]:
    """(note id, score, reached through a link) in A-Mem's own order, without repeats."""
    found: list[tuple[str, float, bool]] = []
    if not system.memories:
        return found
    if impl == "paper":  # the walk of find_related_memories_raw, which returns one string without ids
        notes = list(system.memories.values())
        for i in system.retriever.search(question, k):
            score = system.retriever.last_scores[int(i)]
            found.append((notes[i].id, score, False))
            followed = 0
            for neighbour in notes[i].links:
                if not module.valid_link(neighbour, len(notes)):
                    continue
                found.append((notes[neighbour].id, score, True))
                if followed >= k:
                    break
                followed += 1
    else:
        for hit in system.search_agentic(question, k):
            distance = hit.get("score")  # squared L2 between unit vectors: cosine = 1 - distance / 2
            score = 0.0 if distance is None else 1.0 - float(distance) / 2.0
            found.append((hit["id"], score, bool(hit.get("is_neighbor"))))
    return _without_repeats(found, system)


def _without_repeats(found: list[tuple[str, float, bool]], system: Any) -> list[tuple[str, float, bool]]:
    seen: set[str] = set()
    unique = []
    for item in found:
        if item[0] in system.memories and item[0] not in seen:
            seen.add(item[0])
            unique.append(item)
    return unique


def retrieve_direct(system: Any, impl: str, question: str, k: int) -> list[tuple[str, float]]:
    """A-Mem's direct hits only, in rank order: the same search as `retrieve`, with no links followed.

    Not derived from `retrieve`'s output, because there a direct hit that an earlier hit already linked to
    is recorded as reached through the link.
    """
    if not system.memories:
        return []
    if impl == "paper":
        notes = list(system.memories.values())
        found = [
            (notes[i].id, system.retriever.last_scores[int(i)], False) for i in system.retriever.search(question, k)
        ]
    else:
        found = []
        for hit in system.search_agentic(question, k):
            if not hit.get("is_neighbor"):
                distance = hit.get("score")
                found.append((hit["id"], 0.0 if distance is None else 1.0 - float(distance) / 2.0, False))
    return [(note_id, score) for note_id, score, _ in _without_repeats(found, system)]


def direct_run_dir(out: Path) -> Path:
    """Run directory of the direct-hits-only bundles written from the same memory: amem-X -> amem_direct-X."""
    name = out.name.replace("amem", DIRECT_PLAN, 1) if "amem" in out.name else f"{DIRECT_PLAN}-{out.name}"
    return out.with_name(name)


def run_history(
    history: str,
    notes: list[Note],
    questions: list[dict[str, Any]],
    args: argparse.Namespace,
    model: str,
    encoder: CountingEncoder,
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    from openai import OpenAI

    module, _ = load_amem(args.impl, args.paper_src)
    usage = Usage()
    client = CountingClient(OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=900.0), usage, model)
    context = HistoryContext(history, encoder, client, model, args.temperature)
    context.collection = "mem27_" + re.sub(r"[^A-Za-z0-9]", "_", history)[:24] + f"_{os.getpid()}_{id(context):x}"
    _HERE.context = context
    system = module.AgenticMemorySystem(llm_backend="openai", llm_model=model, evo_threshold=args.evo_threshold)

    began = time.perf_counter()
    failed = links = rewritten = 0
    for note in notes:
        date = note.metadata.get("date_raw") or note.ts
        content = f"[{date}] {turn_text(note)}"
        before = {key: (m.context, list(m.tags)) for key, m in system.memories.items()}
        try:
            given = {}
            if args.impl == "library" and args.note_construction:
                analysis = system.analyze_content(content)
                given = {name: analysis.get(name) for name in ("keywords", "context", "tags")}
            system.add_note(content, time=date, id=note.note_id, **given)
        except Exception as exc:  # noqa: BLE001 - a failed add is counted and reported, never silently dropped
            failed += 1
            if failed <= 3:
                print(f"[amem] {history} {note.note_id}: add failed: {str(exc)[:200]}", flush=True)
            documents = getattr(system.retriever, "corpus", None)
            if documents is not None and len(documents) < len(system.memories):
                system.memories.pop(note.note_id, None)  # paper code: note i must stay document i
            continue
        if note.note_id not in system.memories:
            failed += 1
            continue
        links += len(system.memories[note.note_id].links)
        rewritten += sum(
            (m.context, list(m.tags)) != before[key] for key, m in system.memories.items() if key in before
        )
    build_seconds = time.perf_counter() - began
    cost = {
        **usage.snapshot(),
        **context.counts,
        "notes_stored": len(system.memories),
        "links_added": links,
        "neighbor_updates": rewritten,
        "evolutions": system.evo_cnt,
        "consolidations": system.evo_cnt // args.evo_threshold,
        "failed_adds": failed,
        "build_seconds": build_seconds,
    }

    context.querying = True
    k = args.retrieve_k or config["max_results"]
    bundles = []
    direct: list[dict[str, Any]] = []
    for question in questions:
        began = time.perf_counter()
        try:
            items = retrieve(system, module, args.impl, question["question"], k)
            error = None
        except Exception as exc:  # noqa: BLE001 - an empty bundle with the reason, not a missing question
            items, error = [], str(exc)[:200]
        packed = pack_to_budget(
            [note_id for note_id, _, _ in items],
            [note_passage(system.memories[note_id]) for note_id, _, _ in items],
            [score for _, score, _ in items],
            config["budget_tokens"],
            config["max_results"],
        )
        trace = {"memories_found": len(items), "linked": sum(via for _, _, via in items)}
        trace["stop_reason"] = packed.stop_reason
        if error:
            trace["error"] = error
        bundles.append(
            make_bundle(
                question["question_id"],
                PLAN,
                packed.note_ids,
                packed.passages,
                packed.scores,
                (time.perf_counter() - began) * 1000.0,
                trace,
            )
        )
        # Budget-matched variant from the same memory: A-Mem's direct hits in rank order, without the linked
        # notes its own retrieval interleaves (those take most of a 20-note bundle; see the trace's `linked`).
        try:
            hits = retrieve_direct(system, args.impl, question["question"], k)
        except Exception:  # noqa: BLE001 - recorded on the main bundle's trace above
            hits = []
        packed = pack_to_budget(
            [note_id for note_id, _ in hits],
            [note_passage(system.memories[note_id]) for note_id, _ in hits],
            [score for _, score in hits],
            config["budget_tokens"],
            config["max_results"],
        )
        direct_trace = {"memories_found": len(hits), "linked": 0, "stop_reason": packed.stop_reason}
        if error:
            direct_trace["error"] = error
        direct.append(
            make_bundle(
                question["question_id"],
                DIRECT_PLAN,
                packed.note_ids,
                packed.passages,
                packed.scores,
                (time.perf_counter() - began) * 1000.0,
                direct_trace,
            )
        )
    if args.impl == "library":
        try:
            system.retriever.client.delete_collection(context.collection)
        except Exception:  # noqa: BLE001 - only frees memory
            pass
    info = {
        "history_id": history,
        "turns": len(notes),
        "questions": len(questions),
        "failed_retrievals": sum("error" in b["trace"] for b in bundles),
        "empty_bundles": sum(not b["note_ids"] for b in bundles),
        "cost": cost,
    }
    return bundles, {**info, "direct_bundles": direct}


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="A-Mem on the frozen setup with cost accounting.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, help="run directory for bundles.jsonl and maintenance.json")
    parser.add_argument("--base-url", required=True, help="OpenAI-compatible endpoint of the writer model")
    parser.add_argument("--impl", required=True, choices=["paper", "library"], help="which A-Mem code base")
    parser.add_argument("--paper-src", default=None, help="directory holding the paper code's memory_layer.py")
    parser.add_argument("--note-construction", action="store_true", help="library only: analyze each turn first")
    parser.add_argument("--model", default=None, help="served model name (default: the endpoint's first model)")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--evo-threshold", type=int, default=100, help="A-Mem's default: re-index every 100 evolutions")
    parser.add_argument("--temperature", type=float, default=None, help="writer temperature (default: A-Mem's 0.7)")
    parser.add_argument("--retrieve-k", type=int, default=None, help="notes retrieved (default: config max_results)")
    parser.add_argument("--concurrency", type=int, default=5, help="histories ingested in parallel")
    parser.add_argument("--limit-histories", type=int, default=None)
    parser.add_argument("--limit-turns", type=int, default=None, help="only the first N turns per history (tests)")
    args = parser.parse_args(argv)
    if args.note_construction and args.impl != "library":
        parser.error("--note-construction applies to --impl library; the paper code always builds notes")

    from openai import OpenAI

    dataset, out = Path(args.dataset), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text())
    module, implementation = load_amem(args.impl, args.paper_src)
    model = args.model or OpenAI(base_url=args.base_url, api_key="EMPTY").models.list().data[0].id
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    dims = int(encoder.encode_queries(["dimension probe"]).shape[1])
    notes, questions = load_histories(dataset)
    histories = sorted(notes)[: args.limit_histories]
    print(
        f"{len(histories)} histories, A-Mem {args.impl} ({implementation['commit']}), writer {model}, "
        f"encoder {encoder.name} ({dims}-d)",
        flush=True,
    )
    results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    lock = threading.Lock()

    def work(history: str) -> None:
        turns = notes[history][: args.limit_turns]
        bundles, info = run_history(history, turns, questions.get(history, []), args, model, encoder, config)
        with lock:
            results[history] = (bundles, info)
            cost = info["cost"]
            print(
                f"{time.strftime('%H:%M:%S')} {history}: {info['turns']} turns, {cost['llm_calls']:.0f} LLM calls, "
                f"{cost['llm_prompt_tokens'] + cost['llm_completion_tokens']:.0f} LLM tokens, "
                f"{cost['notes_stored']} notes, {cost['links_added']} links, {cost['neighbor_updates']} neighbour "
                f"updates, {cost['failed_adds']} failed adds, {cost['llm_errors']} LLM errors, "
                f"{cost['unusable_replies']} unusable replies, {cost['build_seconds']:.0f}s",
                flush=True,
            )

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, histories))
    wall = time.perf_counter() - began

    write_jsonl(out / "bundles.jsonl", [b for h in histories for b in results[h][0]])
    direct_out = direct_run_dir(out)
    direct_out.mkdir(parents=True, exist_ok=True)
    write_jsonl(direct_out / "bundles.jsonl", [b for h in histories for b in results[h][1].pop("direct_bundles")])
    infos = [results[h][1] for h in histories]
    turns = sum(info["turns"] for info in infos)
    total = {name: sum(info["cost"][name] for info in infos) for name in infos[0]["cost"]}
    report = {
        "system": "A-Mem (Xu et al., 2025)",
        "amem": implementation,
        "note_construction": args.impl == "paper" or args.note_construction,
        "dataset": dataset.name,
        "writer_model": model,
        "writer_temperature": 0.7 if args.temperature is None else args.temperature,
        "encoder": encoder.name,
        "vector_store": "chromadb (in memory)" if args.impl == "library" else "in-memory matrix, cosine (as paper)",
        "evo_threshold": args.evo_threshold,
        "retrieve_k": args.retrieve_k or config["max_results"],
        "histories": len(histories),
        "turns": turns,
        "questions": sum(info["questions"] for info in infos),
        "failed_retrievals": sum(info["failed_retrievals"] for info in infos),
        "empty_bundles": sum(info["empty_bundles"] for info in infos),
        "wall_seconds": wall,
        "total": total,
        "per_turn": per_turn(total, turns),
        "per_history": infos,
    }
    if args.impl == "paper":  # the paper code's own process-wide tally of failures it absorbed
        report["amem_absorbed_failures"] = dict(getattr(module, "FAILURES", {}))
    (out / "maintenance.json").write_text(json.dumps(report, indent=2))
    (direct_out / "maintenance.json").write_text(json.dumps({**report, "bundles": "direct hits only"}, indent=2))
    print(json.dumps({"turns": turns, "wall_seconds": round(wall, 1), **report["per_turn"]}, indent=2), flush=True)
    return report
