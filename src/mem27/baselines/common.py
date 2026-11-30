"""Shared pieces for running LLM-maintained memory systems on the frozen setup with full cost accounting.

Every memory-system adapter in this package produces two things per dataset:

  bundles.jsonl      one evidence bundle per question in the shared contract (note ids, passages, token count),
                     under the same budget as the simple plans, so the same reader, judge and recall metrics
                     apply to every system.
  maintenance.json   what building the memory cost, per ingested turn: LLM calls, LLM prompt and completion
                     tokens, texts embedded, link updates, and seconds.

`CostLLM` is the only way an adapter talks to the writer model, and `CountingEncoder` the only way it embeds, so
nothing is spent without being counted.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mem27.eval.judge import extra_body_for
from mem27.eval.llm import Cache
from mem27.retrieval.encoder import Encoder
from mem27.schema import Note, count_tokens, read_jsonl

COST_FIELDS = ("llm_calls", "llm_prompt_tokens", "llm_completion_tokens", "llm_seconds", "llm_cached_calls")


class Usage:
    """Thread-safe counters for one unit of accounting (usually one history)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counts: dict[str, float] = dict.fromkeys(COST_FIELDS, 0)

    def add(self, **values: float) -> None:
        with self._lock:
            for name, value in values.items():
                self.counts[name] += value

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            return dict(self.counts)


class CostLLM:
    """Chat client for an OpenAI-compatible endpoint that counts every call and its tokens.

    `chat(system, user, max_tokens)` returns the reply text, the interface the All-Mem code expects. Replies are
    cached on disk by (model, prompts, max_tokens); a cache hit is still counted with its original token usage,
    so cost totals are the same whether or not a run was resumed. `scoped()` gives a view that shares the client
    and cache but counts into its own `Usage`, for per-history accounting under concurrency.

    `fake=True` answers every call with an empty JSON object and no server, for tests on machines without a GPU.
    """

    def __init__(
        self,
        base_url: str | None,
        model: str | None = None,
        cache: str | Path | None = None,
        timeout: float = 900.0,
        fake: bool = False,
    ):
        self.fake = fake
        self.usage = Usage()
        self._cache = Cache(cache) if cache else None
        if fake:
            self.client, self.model = None, model or "fake-llm"
        else:
            from openai import OpenAI

            self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)
            self.model = model or self.client.models.list().data[0].id
        self.extra_body = extra_body_for(self.model)
        # gpt-oss reasons before answering; give it room so the visible answer is not cut off.
        self.headroom = 1024 if "gpt-oss" in self.model.lower() else 0

    def scoped(self) -> CostLLM:
        view = object.__new__(CostLLM)
        view.__dict__.update(self.__dict__)
        view.usage = Usage()
        view._parent = self
        return view

    def _count(self, **values: float) -> None:
        self.usage.add(**values)
        parent = getattr(self, "_parent", None)
        if parent is not None:
            parent.usage.add(**values)

    def chat(self, system: str, user: str, max_tokens: int, temperature: float = 0.0, retries: int = 5) -> str:
        if self.fake:
            self._count(llm_calls=1)
            return "{}"
        key = hashlib.sha256(json.dumps([self.model, system, user, max_tokens, temperature]).encode()).hexdigest()
        hit = self._cache.get(key) if self._cache is not None else None
        if hit is not None:
            self._count(
                llm_calls=1,
                llm_cached_calls=1,
                llm_prompt_tokens=hit["prompt_tokens"],
                llm_completion_tokens=hit["completion_tokens"],
                llm_seconds=hit["seconds"],
            )
            return hit["text"]
        last: Exception | None = None
        for attempt in range(retries):
            try:
                began = time.perf_counter()
                reply = self.client.chat.completions.create(
                    model=self.model,
                    temperature=temperature,
                    max_tokens=max_tokens + self.headroom,
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra_body=self.extra_body,
                )
                out = {
                    "text": (reply.choices[0].message.content or "").strip(),
                    "prompt_tokens": reply.usage.prompt_tokens if reply.usage else 0,
                    "completion_tokens": reply.usage.completion_tokens if reply.usage else 0,
                    "seconds": time.perf_counter() - began,
                }
                if self._cache is not None:
                    self._cache.put(key, out)
                self._count(
                    llm_calls=1,
                    llm_prompt_tokens=out["prompt_tokens"],
                    llm_completion_tokens=out["completion_tokens"],
                    llm_seconds=out["seconds"],
                )
                return out["text"]
            except Exception as exc:  # noqa: BLE001 - server overload or restart: back off and retry
                last = exc
                time.sleep(min(2.0 * (attempt + 1), 10.0))
        raise RuntimeError(f"LLM call to {self.model} failed after {retries} tries: {last}")


class CountingEncoder:
    """Serialises access to one encoder (one GPU model) and counts the passage texts it embeds.

    Counts are kept per calling thread as well as in total, so histories built in parallel threads each get
    their own figure (`texts_here()`).
    """

    def __init__(self, inner: Encoder):
        self.inner, self.name = inner, inner.name
        self._lock = threading.Lock()
        self.texts = 0
        self.seconds = 0.0
        self._by_thread: dict[int, int] = defaultdict(int)

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            began = time.perf_counter()
            out = self.inner.encode_passages(texts)
            self.texts += len(texts)
            self._by_thread[threading.get_ident()] += len(texts)
            self.seconds += time.perf_counter() - began
            return out

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        with self._lock:
            return self.inner.encode_queries(texts)

    def texts_here(self) -> int:
        """Passage texts embedded so far by the calling thread."""
        with self._lock:
            return self._by_thread[threading.get_ident()]


def load_histories(dataset: Path) -> tuple[dict[str, list[Note]], dict[str, list[dict[str, Any]]]]:
    """Turn notes per history in conversation order, and questions per history."""
    notes: dict[str, list[Note]] = defaultdict(list)
    for row in read_jsonl(dataset / "notes.jsonl"):
        if row["turn_idx"] >= 0:
            notes[row["history_id"]].append(Note.from_dict(row))
    for members in notes.values():
        members.sort(key=lambda n: (n.ts, n.session_id, n.turn_idx))
    questions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(dataset / "questions.jsonl"):
        questions[row["history_id"]].append(row)
    return dict(notes), dict(questions)


def turn_text(note: Note) -> str:
    """What a memory system is shown for one turn: 'speaker: utterance', without repeating the speaker."""
    return note.text if note.text.startswith(f"{note.role}: ") else f"{note.role}: {note.text}"


def make_bundle(
    question_id: str, plan: str, note_ids: list[str], passages: list[str], scores: list[float], ms: float, trace: dict
) -> dict[str, Any]:
    return {
        "note_ids": note_ids,
        "passages": passages,
        "scores": scores,
        "total_tokens": sum(count_tokens(p) for p in passages),
        "latency_ms": {"total": ms, "stages": {}},
        "stale_flags": [False] * len(note_ids),
        "trace": {"plan": plan, **trace},
        "question_id": question_id,
        "plan": plan,
    }


def per_turn(total: dict[str, float], turns: int) -> dict[str, float]:
    return {f"{name}_per_turn": value / turns for name, value in total.items()} if turns else {}


class _CountingCompletions:
    def __init__(self, inner: Any, usage: Usage, model: str):
        self._inner, self._usage = inner, usage
        self._extra_body = extra_body_for(model) or {}
        self._headroom = 1024 if "gpt-oss" in model.lower() else 0

    def create(self, **kwargs: Any) -> Any:
        if self._extra_body:
            kwargs["extra_body"] = {**self._extra_body, **(kwargs.get("extra_body") or {})}
        if self._headroom and kwargs.get("max_tokens"):
            kwargs["max_tokens"] += self._headroom
        began = time.perf_counter()
        reply = self._inner.create(**kwargs)
        usage = getattr(reply, "usage", None)
        self._usage.add(
            llm_calls=1,
            llm_prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            llm_completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            llm_seconds=time.perf_counter() - began,
        )
        return reply


class CountingClient:
    """Wraps an `openai.OpenAI` client owned by a third-party memory library so every chat completion is counted.

    It also applies the frozen setup's per-model request settings (thinking off for Qwen3, low reasoning effort
    and output headroom for gpt-oss), which those libraries do not know about. Everything else is delegated.
    """

    def __init__(self, client: Any, usage: Usage, model: str):
        self._client = client
        self.chat = type("Chat", (), {})()
        self.chat.completions = _CountingCompletions(client.chat.completions, usage, model)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


class FakeOpenAIServer:
    """A tiny OpenAI-compatible HTTP server for tests: GET /v1/models and POST /v1/chat/completions.

    `responder(messages) -> str` produces the reply text; token usage is reported as word counts. Use it as a
    context manager; `url` is the base URL to hand to a client.
    """

    def __init__(self, responder: Any, model: str = "fake-model"):
        import http.server

        outer = self
        self.model, self.requests = model, 0

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:  # keep test output quiet
                pass

            def _send(self, payload: dict[str, Any]) -> None:
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:  # noqa: N802 - http.server naming
                self._send({"object": "list", "data": [{"id": outer.model, "object": "model"}]})

            def do_POST(self) -> None:  # noqa: N802
                request = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                messages = request.get("messages", [])
                text = responder(messages)
                with outer._lock:
                    outer.requests += 1
                prompt_tokens = sum(len(str(m.get("content", "")).split()) for m in messages)
                self._send(
                    {
                        "id": "fake",
                        "object": "chat.completion",
                        "model": outer.model,
                        "choices": [
                            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
                        ],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(text.split()),
                            "total_tokens": prompt_tokens + len(text.split()),
                        },
                    }
                )

        self._lock = threading.Lock()
        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    def __enter__(self) -> FakeOpenAIServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
