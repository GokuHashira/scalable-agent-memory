"""MaintainedMemory: the six retrieval plans over a store that takes updates one note at a time (RET-06..09).

The frozen plan classes index a static history and rebuild it on insert. This class keeps the same plan
definitions (same fusion, summary expansion and traversal rules, same token packing) on top of the incremental
indexes in `incremental.py`, and adds what the update experiments need:

* `insert` / `apply_update` do O(note) work on the turn-level BM25 and vector indexes, which are always current.
* The derived components (session summaries, semantic links, the HNSW graph) are refreshed under a
  `RefreshPolicy`: R0 eager (on every update), R1 lazy (when a query touches the session), R2 batched (every N
  updates), or adaptive (eager for sessions read at least as often as written, lazy otherwise).
* Every update returns a work trace (embed_ms, bm25_ms, ann_ms, summary_ms, summary_tokens, links_ms), the format
  `mem27.eval.freshness.maintenance` aggregates. Refresh work a query triggers is charged to that query's
  latency ("refresh" stage) and logged in `query_refresh`, so deferred work is never hidden.
* `retrieve` honours `as_of_time`, sets `stale_flags` from explicit supersessions, and can chase a stale hit to
  the head of its version chain (`version_policy="chase"`).

Structural links (temporal, sibling) are derived from session membership on demand, so they are exact by
construction and cost nothing to maintain; only version and semantic links are stored. With the exact ("flat")
vector index, eagerly maintained semantic links equal a from-scratch rebuild; with HNSW they are approximate.

`summary_tokens` counts the tokens of each re-summarised session (the input an LLM summariser would read); the
summaries themselves are extractive, so `summary_ms` is extraction plus embedding time.
"""

from __future__ import annotations

import bisect
from array import array
from collections.abc import Generator, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from time import perf_counter
from typing import Any

import numpy as np

from mem27.retrieval import ids
from mem27.retrieval.base import Ranked, StageTimer, pack_to_budget, rank
from mem27.retrieval.bounded import BoundedTraversalRetriever
from mem27.retrieval.encoder import Encoder
from mem27.retrieval.hybrid import rrf
from mem27.retrieval.incremental import IncrementalBM25, VectorIndex, top_rows
from mem27.retrieval.links import TYPE_PRIORITY
from mem27.retrieval.one_hop import OneHopRetriever
from mem27.retrieval.plans import plan_id
from mem27.retrieval.summaries import SUMMARY_KIND, build_extractive_summaries
from mem27.schema import EvidenceBundle, Link, Note, RetrievalRequest, Summary, Update, count_tokens

MS_FIELDS = ("embed_ms", "bm25_ms", "ann_ms", "summary_ms", "links_ms")
# Counts kept beside the timings: texts embedded (notes and re-embedded summaries; a cached note embedding still
# counts, as its cost is charged), session summaries rebuilt, and notes whose semantic links were computed.
COUNT_FIELDS = ("embedded_texts", "summaries_refreshed", "links_refreshed")
MODES = ("eager", "lazy", "batched", "adaptive")
PLAN_COMPONENTS = {"p0": (), "p1": (), "p2": (), "p3": ("summary",), "p4": ("links",), "p5": ("links",)}
VERSION_POLICIES = ("flag", "hide", "chase")
RANKED_IDS_KEPT = 200  # full-ranking prefix stored in the trace for Freshness@k


@dataclass(frozen=True)
class RefreshPolicy:
    """When each derived component is brought up to date after an update."""

    summary: str = "eager"
    links: str = "eager"
    ann: str = "eager"
    batch_size: int = 100  # R2: flush every this many updates
    backlog_cap: int = 2000  # adaptive: flush a component once this many items are waiting
    name: str = "R0"

    def __post_init__(self) -> None:
        for component in ("summary", "links", "ann"):
            mode = getattr(self, component)
            if mode not in MODES or (component == "ann" and mode == "adaptive"):
                raise ValueError(f"refresh mode {mode!r} is not valid for {component}; expected one of {MODES}")

    @classmethod
    def named(cls, name: str, batch_size: int = 100) -> RefreshPolicy:
        """R0 eager, R1 lazy, R2 batched, or adaptive (per-session eager/lazy; the ANN graph is batched)."""
        modes = {"R0": "eager", "R1": "lazy", "R2": "batched", "adaptive": "adaptive"}
        if name not in modes:
            raise ValueError(f"unknown refresh policy {name!r}; expected one of {', '.join(modes)}")
        mode = modes[name]
        ann = "batched" if mode == "adaptive" else mode
        return cls(summary=mode, links=mode, ann=ann, batch_size=batch_size, name=name)


class Work:
    """Maintenance work done on behalf of one update or one query."""

    def __init__(self) -> None:
        self.fields: dict[str, Any] = {name: 0.0 for name in MS_FIELDS}
        self.fields["summary_tokens"] = 0
        for name in COUNT_FIELDS:  # machine-independent work counts, next to the timings
            self.fields[name] = 0

    @contextmanager
    def timed(self, name: str) -> Generator[None]:
        began = perf_counter()
        try:
            yield
        finally:
            self.fields[name] += (perf_counter() - began) * 1000.0

    def any(self) -> bool:
        return any(self.fields.values())


@dataclass
class _Session:
    key: str
    turns: list[tuple[int, str]] = field(default_factory=list)  # (turn_idx, note_id), sorted
    parent: str | None = None
    ts: str | None = None  # the parent's timestamp, else the first turn's


def _epoch(ts: str) -> float:
    try:
        moment = datetime.fromisoformat(ts)
    except ValueError as exc:
        raise ValueError(f"timestamp {ts!r} is not ISO-8601; fix the notes or the request's as_of_time") from exc
    return (moment if moment.tzinfo else moment.replace(tzinfo=UTC)).timestamp()


class MaintainedMemory:
    """One fixed plan over an updatable store. Implements the shared Retriever protocol plus `apply_update`."""

    def __init__(
        self,
        encoder: Encoder | None,
        config: dict[str, Any],
        plan: str = "hybrid",
        policy: RefreshPolicy | None = None,
        ann: str = "flat",
        rebuild_every: int = 0,
        version_policy: str = "flag",
        components: Iterable[str] | None = None,
        precomputed: Mapping[str, np.ndarray] | None = None,
        precomputed_embed_ms: float = 0.0,
    ):
        """`components` overrides which derived components are maintained (default: those the plan reads).

        `precomputed` maps note ids to embeddings computed elsewhere; a hit is traced with
        `precomputed_embed_ms` (the per-note cost measured when they were computed) and `embed_cached`.
        `rebuild_every` rebuilds the HNSW graph from scratch after that many incremental inserts (0 = never).
        """
        self.plan_id = plan_id(plan)
        if self.plan_id != "p0" and encoder is None:
            raise ValueError(f"plan {plan} embeds queries; pass an encoder (only bm25 runs without one)")
        if version_policy not in VERSION_POLICIES:
            raise ValueError(f"unknown version_policy {version_policy!r}; expected one of {VERSION_POLICIES}")
        self.encoder = encoder
        self.policy = policy or RefreshPolicy()
        self.version_policy = version_policy
        self.rebuild_every = rebuild_every
        self.precomputed = precomputed or {}
        self.precomputed_embed_ms = precomputed_embed_ms
        wanted = set(PLAN_COMPONENTS[self.plan_id] if components is None else components)
        if wanted - {"summary", "links"}:
            raise ValueError(f"unknown components {sorted(wanted - {'summary', 'links'})}; expected summary, links")
        self._use_summary, self._use_links = "summary" in wanted, "links" in wanted
        self._dense = encoder is not None
        if (self._use_summary or self._use_links) and not self._dense:
            raise ValueError("summaries and links need embeddings; pass an encoder")
        self._bm25_args = (config["bm25"]["k1"], config["bm25"]["b"])
        self._ann_kind = ann
        self.rrf_k, self.depth = config["hybrid"]["rrf_k"], config["hybrid"]["depth"]
        self.top_sessions = config["summary_first"]["top_sessions"]
        self.semantic_k = config["links"]["semantic_k"]
        trav = config["traversal"]
        self.n_anchors = trav["anchors"]
        # The frozen classes supply the expansion rules; they only read `.links.neighbours`, which this store serves.
        self._one_hop = OneHopRetriever(None, links=self, anchors=trav["anchors"])  # type: ignore[arg-type]
        self._bounded = BoundedTraversalRetriever(
            None,  # type: ignore[arg-type]
            links=self,  # type: ignore[arg-type]
            anchors=trav["anchors"],
            hops=trav["hops"],
            cap=trav["cap"],
        )
        self._built = False
        self._reset()

    # --- state --------------------------------------------------------------------------------------------------

    def _reset(self) -> None:
        self._notes: dict[str, Note] = {}
        self._ids: list[str] = []
        self._row: dict[str, int] = {}
        self._epochs = array("d")
        self._max_epoch = -np.inf
        self._tokens: dict[str, int] = {}
        self.bm25 = IncrementalBM25(*self._bm25_args)
        self.vec = VectorIndex(self._ann_kind)
        self._sessions: dict[str, _Session] = {}
        self._order: list[tuple[str, str]] = []  # (session ts, key), sorted
        self._version: dict[str, set[str]] = {}
        self._superseded_by: dict[str, str] = {}
        self._sem: dict[int, list[tuple[float, int]]] = {}
        self._kth = np.full(1024, -np.inf)
        self._pending_links: dict[str, set[int]] = {}
        self._n_pending_links = 0
        self._summaries: dict[str, Summary] = {}
        self._sum_bm25 = IncrementalBM25(*self._bm25_args, removable=True)
        self._sum_vec = VectorIndex("flat")
        self._sum_keys: list[str] = []
        self._sum_row: dict[str, int] = {}
        self._sum_live = bytearray()
        self._stale_summaries: set[str] = set()
        self._updates: dict[str, int] = {}
        self._touches: dict[str, int] = {}
        self._inserts = 0
        self.ann_rebuilds = 0
        self.query_refresh: list[dict[str, Any]] = []
        self.build_work: dict[str, Any] = {}

    @property
    def is_built(self) -> bool:
        return self._built

    def _require_built(self) -> None:
        if not self._built:
            raise RuntimeError("store not built: call build() on MaintainedMemory first (an empty list is fine)")

    def note(self, note_id: str) -> Note:
        return self._notes[note_id]

    def __len__(self) -> int:
        return len(self._ids)

    def export_embeddings(self) -> tuple[list[str], np.ndarray]:
        """Note ids and their fp16 embeddings in row order, for reuse as `precomputed` by another run."""
        return list(self._ids), self.vec.matrix.astype(np.float16)

    @property
    def components(self) -> list[str]:
        """Derived components this store maintains under the refresh policy (the HNSW graph counts as one)."""
        names = [name for name, used in (("summary", self._use_summary), ("links", self._use_links)) if used]
        return [*names, "ann"] if self.vec.kind == "hnsw" else names

    def stats(self) -> dict[str, int]:
        return {
            "notes": len(self._ids),
            "sessions": len(self._sessions),
            "stale_summaries": len(self._stale_summaries),
            "pending_links": self._n_pending_links,
            "pending_ann": self.vec.pending,
            "ann_rebuilds": self.ann_rebuilds,
        }

    # --- sessions and links -------------------------------------------------------------------------------------

    def _session_key(self, note: Note) -> str:
        return ids.session_key(note.history_id, note.session_id)

    def _register(self, note: Note) -> None:
        """Records the note and keeps its session, and the time order of sessions, current."""
        if note.note_id in self._notes:
            raise ValueError(f"note {note.note_id} already exists; a correction must be a new note that supersedes it")
        self._notes[note.note_id] = note
        key = self._session_key(note)
        sess = self._sessions.setdefault(key, _Session(key))
        if note.is_session_parent:
            sess.parent = note.note_id
        else:
            bisect.insort(sess.turns, (note.turn_idx, note.note_id))
        ts = self._notes[sess.parent or sess.turns[0][1]].ts
        if ts != sess.ts:
            if sess.ts is not None:
                self._order.pop(bisect.bisect_left(self._order, (sess.ts, key)))
            bisect.insort(self._order, (ts, key))
            sess.ts = ts

    def _adjacent(self, sess: _Session) -> tuple[_Session | None, _Session | None]:
        at = bisect.bisect_left(self._order, (sess.ts or "", sess.key))
        before = self._sessions[self._order[at - 1][1]] if at > 0 else None
        after = self._sessions[self._order[at + 1][1]] if at + 1 < len(self._order) else None
        return before, after

    def neighbours(self, note_id: str) -> list[Link]:
        """Links of a note, sorted by type priority then target id (the order traversal relies on).

        Same link definitions as `links.build_links`; a note whose semantic links are still pending has none yet.
        """
        note = self._notes.get(note_id)
        if note is None:
            return []
        sess = self._sessions[self._session_key(note)]
        before, after = self._adjacent(sess)
        edges: dict[tuple[str, str], float] = {}
        if note.is_session_parent:
            for _, turn in sess.turns:
                edges[("sibling", turn)] = 1.0
            for other in (before, after):
                if other is not None and other.parent is not None:
                    edges[("temporal", other.parent)] = 1.0
        else:
            at = bisect.bisect_left(sess.turns, (note.turn_idx, note_id))
            if at > 0:
                edges[("temporal", sess.turns[at - 1][1])] = 1.0
            elif before is not None and before.turns:
                edges[("temporal", before.turns[-1][1])] = 1.0
            if at + 1 < len(sess.turns):
                edges[("temporal", sess.turns[at + 1][1])] = 1.0
            elif after is not None and after.turns:
                edges[("temporal", after.turns[0][1])] = 1.0
            for _, turn in sess.turns:
                if turn != note_id:
                    edges[("sibling", turn)] = 1.0
            if sess.parent is not None:
                edges[("sibling", sess.parent)] = 1.0
            for score, row in self._sem.get(self._row[note_id], ()):
                edges[("semantic", self._ids[row])] = score
        for other_id in self._version.get(note_id, ()):
            edges[("version", other_id)] = 1.0
        ordered = sorted(edges.items(), key=lambda e: (TYPE_PRIORITY[e[0][0]], e[0][1]))
        return [Link(type=kind, target_note_id=target, weight=weight) for (kind, target), weight in ordered]

    def _add_version_link(self, note: Note) -> None:
        old = note.supersedes_note_id
        if old is None:
            return
        if old not in self._notes:
            raise ValueError(f"{note.note_id} supersedes missing note {old}; fix the update stream")
        self._version.setdefault(note.note_id, set()).add(old)
        self._version.setdefault(old, set()).add(note.note_id)
        self._superseded_by[old] = note.note_id
        # An explicit pointer closes the old note whether it arrives in the base corpus or as an update; the
        # generator's notes.jsonl carries the pointers of base-corpus supersessions but leaves valid_to open.
        if self._notes[old].valid_to is None:
            self._notes[old].valid_to = note.ts

    def _sim(self, a: int, b: int) -> float:
        """Cosine of two rows, computed the same way whichever note asks, so incremental and rebuilt links agree."""
        low, high = (a, b) if a < b else (b, a)
        return float(np.dot(self.vec.matrix[low], self.vec.matrix[high]))

    def _sem_key(self, item: tuple[float, int]) -> tuple[float, str]:
        return (-item[0], self._ids[item[1]])

    def _set_own_links(self, row: int, candidates: Iterable[int]) -> None:
        scored = sorted(((self._sim(row, c), c) for c in candidates), key=self._sem_key)[: self.semantic_k]
        self._sem[row] = scored
        self._kth[row] = scored[-1][0] if len(scored) >= self.semantic_k else -np.inf

    def _offer_link(self, target: int, row: int) -> None:
        """`row` is new to `target`: keep it if it belongs in the target's top-k semantic links."""
        current = self._sem.get(target, [])
        if any(existing == row for _, existing in current):
            return
        merged = sorted([*current, (self._sim(target, row), row)], key=self._sem_key)[: self.semantic_k]
        if merged != current:
            self._sem[target] = merged
            self._kth[target] = merged[-1][0] if len(merged) >= self.semantic_k else -np.inf

    def _refresh_links(self, rows: Iterable[int], work: Work) -> None:
        """Computes the semantic links of pending rows and offers each row to the notes it is now close to."""
        with work.timed("links_ms"):
            for row in sorted(rows):
                vector = self.vec.matrix[row]
                if self.vec.kind == "flat":
                    sims = self.vec.scan(vector)
                    sims[row] = -np.inf
                    self._set_own_links(row, [r for r, _ in top_rows(sims, self.semantic_k + 4)])
                    # Pending rows carry kth = +inf, so they are skipped here and computed whole at their own turn.
                    affected = np.flatnonzero(sims >= self._kth[: len(sims)] - 1e-6).tolist()
                else:
                    affected = [r for r, _ in self.vec.search(vector, 4 * self.semantic_k + 1) if r != row]
                    self._set_own_links(row, affected)
                    affected = [r for r in affected if not np.isposinf(self._kth[r])]
                for target in affected:
                    if target != row:
                        self._offer_link(target, row)
                key = self._session_key(self._notes[self._ids[row]])
                waiting = self._pending_links.get(key)
                if waiting is not None and row in waiting:
                    waiting.discard(row)
                    self._n_pending_links -= 1
                    if not waiting:
                        del self._pending_links[key]
                work.fields["links_refreshed"] += 1

    def _rebuild_links(self, work: Work) -> None:
        """Semantic links of every note from scratch (exact for flat, ANN candidates for HNSW)."""
        with work.timed("links_ms"):
            self._sem.clear()
            self._pending_links.clear()
            self._n_pending_links = 0
            count, emb = self.vec.n, self.vec.matrix
            if self.vec.kind == "flat":
                for start in range(0, count, 256):
                    block = emb[start : start + 256] @ emb.T
                    for offset in range(len(block)):
                        row = start + offset
                        block[offset, row] = -np.inf
                        self._set_own_links(row, [r for r, _ in top_rows(block[offset], self.semantic_k + 4)])
            elif count:
                width = min(count, 4 * self.semantic_k + 1)
                for start in range(0, count, 4096):
                    found = self.vec.search_batch(emb[start : start + 4096], width)
                    for offset, candidates in enumerate(found):
                        row = start + offset
                        self._set_own_links(row, [int(c) for c in candidates if c >= 0 and c != row])
        work.fields["links_refreshed"] += count

    # --- summaries ----------------------------------------------------------------------------------------------

    def _note_tokens(self, note_id: str) -> int:
        if note_id not in self._tokens:
            self._tokens[note_id] = count_tokens(self._notes[note_id].text)
        return self._tokens[note_id]

    def _refresh_summaries(self, keys: Iterable[str], work: Work) -> None:
        """Re-summarises the given sessions and swaps their rows in the summary index."""
        keys = sorted(k for k in keys if self._sessions[k].turns)
        if not keys:
            return
        assert self.encoder is not None
        with work.timed("summary_ms"):
            fresh = []
            for key in keys:
                turns = [self._notes[nid] for _, nid in self._sessions[key].turns]
                fresh.append(build_extractive_summaries(turns, created_ts=max(n.ts for n in turns))[0])
            vectors = self.encoder.encode_passages([s.text for s in fresh])
            for key, summary, vector in zip(keys, fresh, vectors, strict=True):
                old = self._sum_row.get(key)
                if old is not None:
                    self._sum_bm25.remove(old)
                    self._sum_live[old] = 0
                self._sum_row[key] = self._sum_bm25.add(summary.text)
                self._sum_vec.add(vector)
                self._sum_keys.append(key)
                self._sum_live.append(1)
                self._summaries[key] = summary
                self._stale_summaries.discard(key)
        work.fields["summary_tokens"] += sum(self._note_tokens(nid) for k in keys for _, nid in self._sessions[k].turns)
        work.fields["embedded_texts"] += len(keys)
        work.fields["summaries_refreshed"] += len(keys)

    def summary(self, history_id: str, session_id: str) -> Summary | None:
        """The session's current summary record; `stale` is True while newer turns are not reflected in it."""
        return self._summaries.get(ids.session_key(history_id, session_id))

    # --- build and updates --------------------------------------------------------------------------------------

    def _embed(self, notes: list[Note], work: Work) -> tuple[np.ndarray, bool]:
        """Embeddings for `notes` (precomputed where available) and whether all of them were precomputed."""
        missing = [n for n in notes if n.note_id not in self.precomputed]
        fresh: dict[str, np.ndarray] = {}
        if missing:
            assert self.encoder is not None
            with work.timed("embed_ms"):
                vectors = self.encoder.encode_passages([n.text for n in missing])
            fresh = {n.note_id: v for n, v in zip(missing, vectors, strict=True)}
        work.fields["embed_ms"] += self.precomputed_embed_ms * (len(notes) - len(missing))
        work.fields["embedded_texts"] += len(notes)
        rows = [fresh[n.note_id] if n.note_id in fresh else self.precomputed[n.note_id] for n in notes]
        return np.asarray(rows, dtype=np.float32), not missing

    def _index_turns(self, turns: list[Note], work: Work) -> tuple[list[int], bool]:
        """Adds turn notes to the always-current indexes (BM25, vectors, timestamps); returns their rows."""
        if not turns:
            return [], False
        cached = False
        if self._dense:
            vectors, cached = self._embed(turns, work)
            with work.timed("ann_ms"):
                self.vec.add(vectors)
        rows = []
        with work.timed("bm25_ms"):
            for note in turns:
                row = self.bm25.add(note.text)
                self._ids.append(note.note_id)
                self._row[note.note_id] = row
                rows.append(row)
        for note in turns:
            moment = _epoch(note.ts)
            self._epochs.append(moment)
            self._max_epoch = max(self._max_epoch, moment)
        if rows[-1] >= len(self._kth):
            grown = np.full(max(rows[-1] + 1, 2 * len(self._kth)), -np.inf)
            grown[: len(self._kth)] = self._kth
            self._kth = grown
        return rows, cached

    def _commit_ann(self) -> None:
        self.vec.commit()
        if self.rebuild_every and self.vec.since_rebuild >= self.rebuild_every:
            self.vec.rebuild()
            self.ann_rebuilds += 1

    def build(self, notes: Iterable[Note], summaries: Iterable[Summary] | None = None) -> None:
        """Indexes the base corpus with every derived component fresh. `summaries` is accepted for the shared
        protocol and ignored: the store derives its own so it can refresh them."""
        self._reset()
        work = Work()
        note_list = list(notes)
        for note in note_list:
            self._register(note)
        self._index_turns([n for n in note_list if not n.is_session_parent], work)
        for note in note_list:
            self._add_version_link(note)
        with work.timed("ann_ms"):
            self.vec.commit()
        if self._use_summary:
            self._refresh_summaries(list(self._sessions), work)
        if self._use_links:
            self._rebuild_links(work)
        self.build_work = dict(work.fields)
        self._built = True

    def _hot(self, key: str) -> bool:
        """Adaptive rule: a session read at least as often as it is written is kept fresh eagerly."""
        touches = self._touches.get(key, 0)
        return touches > 0 and touches >= self._updates.get(key, 0)

    def _mode(self, component: str, key: str) -> str:
        mode = getattr(self.policy, component)
        if mode == "adaptive":
            return "eager" if self._hot(key) else "lazy"
        return mode

    def _flush(self, components: Iterable[str], work: Work) -> None:
        for component in components:
            if component == "ann" and self.vec.pending:
                with work.timed("ann_ms"):
                    self._commit_ann()
            if component == "summary" and self._stale_summaries:
                self._refresh_summaries(list(self._stale_summaries), work)
            if component == "links" and self._n_pending_links:
                self._refresh_links([r for rows in self._pending_links.values() for r in rows], work)

    def flush(self) -> dict[str, Any]:
        """Brings every derived component up to date now (e.g. at the end of a stream); returns the work done."""
        self._require_built()
        work = Work()
        self._flush(("ann", "summary", "links"), work)
        return dict(work.fields)

    def insert(self, note: Note) -> dict[str, Any]:
        """Adds one note and returns its maintenance trace. Turn-level indexes are updated immediately; derived
        components follow the refresh policy, and any batch flush this update triggers is included in its trace."""
        self._require_built()
        work = Work()
        self._register(note)
        if note.is_session_parent:
            return dict(work.fields)
        rows, cached = self._index_turns([note], work)
        self._add_version_link(note)
        key = self._session_key(note)
        self._inserts += 1
        self._updates[key] = self._updates.get(key, 0) + 1
        if self.vec.pending and self.policy.ann == "eager":
            with work.timed("ann_ms"):
                self._commit_ann()
        if self._use_summary:
            self._stale_summaries.add(key)
            if key in self._summaries:
                self._summaries[key].stale = True
            if self._mode("summary", key) == "eager":
                self._refresh_summaries([key], work)
        if self._use_links:
            self._pending_links.setdefault(key, set()).add(rows[0])
            self._n_pending_links += 1
            self._kth[rows[0]] = np.inf
            if self._mode("links", key) == "eager":
                self._refresh_links(list(self._pending_links[key]), work)
        if self._inserts % self.policy.batch_size == 0:
            self._flush([c for c in ("ann", "summary", "links") if getattr(self.policy, c) == "batched"], work)
        overdue = []
        if self.policy.summary == "adaptive" and len(self._stale_summaries) > self.policy.backlog_cap:
            overdue.append("summary")
        if self.policy.links == "adaptive" and self._n_pending_links > self.policy.backlog_cap:
            overdue.append("links")
        self._flush(overdue, work)
        trace = dict(work.fields)
        if cached:
            trace["embed_cached"] = True
        return trace

    def apply_update(self, update: Update | dict[str, Any]) -> dict[str, Any]:
        """add | correct | supersede. Nothing is deleted: an explicit correction or supersession closes the old
        note (`valid_to`) and links the new one to it; an implicit one is just an insert the system must infer."""
        up = update if isinstance(update, dict) else update.__dict__
        note = up["note"] if isinstance(up["note"], Note) else Note.from_dict(up["note"])
        old_id = up.get("supersedes_note_id")
        if up["op"] in ("supersede", "correct") and up.get("explicit") and old_id:
            old = self._notes.get(old_id)
            if old is None:
                raise ValueError(f"update {up.get('update_id')} supersedes missing note {old_id}; fix the stream")
            if old.valid_to is None:
                old.valid_to = up["ts"]
            note.supersedes_note_id = old_id
        return self.insert(note)

    def rebuild(self) -> dict[str, Any]:
        """Rebuilds every index and derived component from the stored notes, reusing embeddings (the
        full-rebuild baseline for incremental maintenance). Returns the work it took."""
        self._require_built()
        work = Work()
        with work.timed("bm25_ms"):
            self.bm25 = IncrementalBM25(*self._bm25_args)
            for note_id in self._ids:
                self.bm25.add(self._notes[note_id].text)
        with work.timed("ann_ms"):
            self.vec.rebuild()
        if self._use_summary:
            self._summaries.clear()
            self._sum_bm25 = IncrementalBM25(*self._bm25_args, removable=True)
            self._sum_vec = VectorIndex("flat")
            self._sum_keys, self._sum_row, self._sum_live = [], {}, bytearray()
            self._stale_summaries.clear()
            self._refresh_summaries(list(self._sessions), work)
        if self._use_links:
            self._kth[:] = -np.inf
            self._rebuild_links(work)
        return dict(work.fields)

    def index_health(self, n_probes: int = 1000, k: int = 10, seed: int = 0) -> dict[str, Any]:
        """HNSW recall@k against brute force on probe queries (H5), using the shared index-health tools."""
        from mem27.eval.index_health import brute_force_topk, recall_at_k, sample_probes

        if self.vec.kind != "hnsw" or not self.vec.committed:
            raise RuntimeError("index_health measures the HNSW graph; build the store with ann='hnsw' first")
        live = self.vec.matrix[: self.vec.committed]
        probes = sample_probes(live, n_probes, seed)
        began = perf_counter()
        found = self.vec.search_batch(probes, k)
        search_ms = (perf_counter() - began) * 1000.0 / len(probes)
        return {
            "n_live": len(live),
            f"recall@{k}": recall_at_k(found, brute_force_topk(live, probes, k)),
            "search_ms_per_query": search_ms,
            "since_rebuild": self.vec.since_rebuild,
            "ann_rebuilds": self.ann_rebuilds,
        }

    # --- retrieval ----------------------------------------------------------------------------------------------

    def _visible(self, as_of: str | None) -> np.ndarray | None:
        """Row mask of notes that exist at `as_of`, or None when every note does."""
        if as_of is None:
            return None
        moment = _epoch(as_of)
        if moment >= self._max_epoch:
            return None
        return np.frombuffer(self._epochs, dtype=np.float64) <= moment

    def _to_ranked(self, hits: list[tuple[int, float]], depth: int) -> Ranked:
        return rank({self._ids[row]: score for row, score in hits})[:depth]

    def _lexical(self, query: str, depth: int, mask: np.ndarray | None) -> Ranked:
        return self._to_ranked(self.bm25.search(query, depth, mask), depth)

    def _similarity(self, qvec: np.ndarray, note_ids: Iterable[str], mask: np.ndarray | None) -> dict[str, float]:
        rows = [self._row[nid] for nid in note_ids if nid in self._row]
        rows = [r for r in rows if mask is None or mask[r]]
        sims = self.vec.matrix[rows] @ qvec.astype(np.float32) if rows else np.zeros(0)
        return {self._ids[r]: float(s) for r, s in zip(rows, sims, strict=True)}

    def _touch(self, keys: Iterable[str], work: Work) -> None:
        """A query reached these sessions: count the touch and do the refresh work a lazy policy deferred."""
        keys = sorted(set(keys))
        for key in keys:
            self._touches[key] = self._touches.get(key, 0) + 1
        if self._use_summary and self.policy.summary in ("lazy", "adaptive"):
            self._refresh_summaries([k for k in keys if k in self._stale_summaries], work)
        if self._use_links and self.policy.links in ("lazy", "adaptive"):
            rows = [r for k in keys for r in self._pending_links.get(k, ())]
            if rows:
                self._refresh_links(rows, work)

    def _sessions_of(self, ranked: Ranked) -> list[str]:
        return [ids.session_key_of_note(nid) for nid, _ in ranked]

    def _fuse(self, query: str, qvec: np.ndarray, mask: np.ndarray | None, timer: StageTimer) -> Ranked:
        with timer.stage("bm25"):
            lexical = self._lexical(query, self.depth, mask)
        with timer.stage("dense"):
            semantic = self._to_ranked(self.vec.search(qvec, self.depth, mask), self.depth)
        with timer.stage("fuse"):
            return rrf([lexical, semantic], self.rrf_k)

    def _summary_first(
        self, req: RetrievalRequest, qvec: np.ndarray, mask: np.ndarray | None, timer: StageTimer, work: Work
    ) -> tuple[Ranked, dict[str, Any]]:
        if self.policy.summary in ("lazy", "adaptive"):
            with timer.stage("probe"):
                probed = self._sessions_of(self._lexical(req.query, self.depth, mask))
            with timer.stage("refresh"):
                self._touch(probed, work)
        live = np.frombuffer(self._sum_live, dtype=np.uint8).astype(bool)
        with timer.stage("summary_bm25"):
            lexical = self._sum_bm25.search(req.query, self.depth, live)
        with timer.stage("summary_dense"):
            semantic = self._sum_vec.search(qvec, self.depth, live)
        with timer.stage("summary_fuse"):
            by_key = [rank({self._sum_keys[r]: s for r, s in hits})[: self.depth] for hits in (lexical, semantic)]
            sessions = [key for key, _ in rrf(by_key, self.rrf_k)[: self.top_sessions]]
        with timer.stage("expand"):
            candidates = [nid for key in sessions for _, nid in self._sessions[key].turns]
        with timer.stage("rank"):
            ranked = rank(self._similarity(qvec, candidates, mask))
        stale = [key for key in sessions if key in self._stale_summaries]
        return ranked, {"summary_kind": SUMMARY_KIND, "sessions": sessions, "stale_sessions": stale}

    def _traverse(
        self, req: RetrievalRequest, qvec: np.ndarray, mask: np.ndarray | None, timer: StageTimer, work: Work
    ) -> tuple[Ranked, dict[str, Any]]:
        fused = self._fuse(req.query, qvec, mask, timer)
        if self.policy.links in ("lazy", "adaptive"):
            with timer.stage("refresh"):
                self._touch(self._sessions_of(fused), work)
        anchors = [nid for nid, _ in fused[: self.n_anchors]]
        if not anchors:
            return [], {"anchors": []}
        with timer.stage("expand"):
            expander = self._one_hop if self.plan_id == "p4" else self._bounded
            candidates, trace = expander._expand(anchors)
        with timer.stage("rerank"):
            anchor_scores = self._similarity(qvec, anchors, mask)
            ranked = [(a, anchor_scores.get(a, 0.0)) for a in anchors]
            ranked += rank(self._similarity(qvec, candidates, mask))  # session parents have no row: never evidence
        if "stop_reason" in trace:
            trace["expand_stop"] = trace.pop("stop_reason")
        return ranked, {"anchors": anchors, **trace}

    def _search(
        self, req: RetrievalRequest, mask: np.ndarray | None, timer: StageTimer, work: Work
    ) -> tuple[Ranked, dict[str, Any]]:
        if self.plan_id == "p0":
            with timer.stage("bm25"):
                return self._lexical(req.query, req.max_results, mask), {}
        assert self.encoder is not None
        with timer.stage("encode_query"):
            qvec = self.encoder.encode_queries([req.query])[0]
        if self.plan_id == "p1":
            with timer.stage("dense"):
                return self._to_ranked(self.vec.search(qvec, req.max_results, mask), req.max_results), {}
        if self.plan_id == "p2":
            return self._fuse(req.query, qvec, mask, timer)[: req.max_results], {}
        if self.plan_id == "p3":
            return self._summary_first(req, qvec, mask, timer, work)
        return self._traverse(req, qvec, mask, timer, work)

    def is_stale(self, note_id: str, as_of: str | None = None) -> bool:
        """True when an explicit supersession has closed the note by `as_of` (or at all, without `as_of`)."""
        valid_to = self._notes[note_id].valid_to
        return valid_to is not None and (as_of is None or valid_to <= as_of)

    def latest_version(self, note_id: str, as_of: str | None = None) -> str:
        """Head of the note's version chain among notes that exist at `as_of`."""
        head = note_id
        while head in self._superseded_by:
            newer = self._superseded_by[head]
            if as_of is not None and self._notes[newer].ts > as_of:
                break
            head = newer
        return head

    def _apply_version_policy(self, ranked: Ranked, as_of: str | None) -> Ranked:
        if self.version_policy == "flag" or not self._superseded_by:
            return ranked
        if self.version_policy == "hide":
            return [(nid, score) for nid, score in ranked if not self.is_stale(nid, as_of)]
        placed: set[str] = set()
        chased: Ranked = []
        for nid, score in ranked:  # chase: the latest version goes directly above its first stale hit
            if nid in placed:
                continue  # a latest version already moved up
            if self.is_stale(nid, as_of):
                head = self.latest_version(nid, as_of)
                if head not in placed:
                    placed.add(head)
                    chased.append((head, score))
            placed.add(nid)
            chased.append((nid, score))
        return chased

    def retrieve(self, req: RetrievalRequest) -> EvidenceBundle:
        self._require_built()
        timer, work = StageTimer(), Work()
        mask = self._visible(req.as_of_time)
        if self.vec.pending and self.policy.ann == "lazy":
            with timer.stage("refresh"), work.timed("ann_ms"):
                self._commit_ann()
        ranked, trace = self._search(req, mask, timer, work)
        with timer.stage("version"):
            ranked = self._apply_version_policy(ranked, req.as_of_time)
        with timer.stage("pack"):
            note_ids = [nid for nid, _ in ranked]
            packed = pack_to_budget(
                note_ids,
                [self._notes[nid].text for nid in note_ids],
                [score for _, score in ranked],
                req.budget_tokens,
                req.max_results,
            )
        if work.any():
            trace["refresh"] = dict(work.fields)
            self.query_refresh.append({"question_id": req.question_id, **work.fields})
        return EvidenceBundle(
            note_ids=packed.note_ids,
            passages=packed.passages,
            scores=packed.scores,
            total_tokens=packed.total_tokens,
            latency_ms={"total": timer.total_ms(), "stages": dict(timer.stages)},
            stale_flags=[self.is_stale(nid, req.as_of_time) for nid in packed.note_ids],
            trace={
                "plan": self.plan_id,
                "policy": self.policy.name,
                "stop_reason": packed.stop_reason if note_ids else "no_match",
                "truncated": packed.truncated,
                "ranked_ids": note_ids[:RANKED_IDS_KEPT],
                **trace,
            },
            question_id=req.question_id,
            plan=self.plan_id,
        )
