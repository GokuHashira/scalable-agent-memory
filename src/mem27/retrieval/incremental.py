"""Append-only index primitives for the update stream: an inverted-index BM25 and a growable vector index.

The frozen plans (bm25.py, dense.py) rebuild a whole history on every insert, which is fine for the static
LongMemEval runs but not for a 10K-1M note stream. These two classes take one note at a time in O(note) work and
are the substrate of `maintained.MaintainedMemory`. Both address notes by row number; the caller owns the
row -> note id mapping, so rows of the two indexes stay aligned.
"""

from __future__ import annotations

import math
from array import array
from collections import Counter

import numpy as np

from mem27.retrieval.bm25 import tokenize

Hits = list[tuple[int, float]]  # (row, score), unordered; the caller ranks by (-score, note id)


def top_rows(scores: np.ndarray, depth: int, floor: float = -np.inf) -> Hits:
    """Rows scoring above `floor`, cut to the best `depth` but keeping every row tied with the last one.

    Ties are kept so the caller's id-based tie-break decides the order, not numpy's partition.
    """
    rows = np.flatnonzero(scores > floor)
    if depth <= 0 or rows.size == 0:
        return []
    if rows.size > depth:
        kth = np.partition(scores[rows], rows.size - depth)[rows.size - depth]
        rows = rows[scores[rows] >= kth]
    return [(int(r), float(scores[r])) for r in rows]


class IncrementalBM25:
    """BM25 over an inverted index that grows one document at a time.

    score(q, d) = sum over distinct query terms of idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl)),
    idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5)). Statistics (N, df, avgdl) always describe the live documents, so
    the scores after n inserts equal those of an index built from the same n documents at once.

    `removable=True` keeps each document's terms so `remove(row)` can retire it (used for refreshed summaries);
    retired rows keep their postings but never score.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75, removable: bool = False):
        self.k1, self.b = k1, b
        self._rows: dict[str, array] = {}
        self._tfs: dict[str, array] = {}
        self._df: dict[str, int] = {}
        self._dl = array("f")
        self._terms: list[list[str]] | None = [] if removable else None
        self._dead: set[int] = set()
        self.n_live = 0
        self.len_sum = 0

    def __len__(self) -> int:
        return len(self._dl)

    def add(self, text: str) -> int:
        counts = Counter(tokenize(text))
        row = len(self._dl)
        length = sum(counts.values())
        self._dl.append(length)
        self.len_sum += length
        self.n_live += 1
        for term, tf in counts.items():
            if term not in self._rows:
                self._rows[term], self._tfs[term], self._df[term] = array("q"), array("f"), 0
            self._rows[term].append(row)
            self._tfs[term].append(tf)
            self._df[term] += 1
        if self._terms is not None:
            self._terms.append(list(counts))
        return row

    def remove(self, row: int) -> None:
        if self._terms is None:
            raise RuntimeError("IncrementalBM25.remove needs removable=True at construction")
        if row in self._dead:
            return
        self._dead.add(row)
        self.n_live -= 1
        self.len_sum -= int(self._dl[row])
        for term in self._terms[row]:
            self._df[term] -= 1

    def scores(self, query: str, mask: np.ndarray | None = None) -> np.ndarray:
        """BM25 score of every row (0 where no query term matches, the row is retired, or `mask` is False)."""
        n = len(self._dl)
        out = np.zeros(n, dtype=np.float64)
        if n == 0 or self.n_live == 0:
            return out
        avg = self.len_sum / self.n_live or 1.0
        dl = np.frombuffer(self._dl, dtype=np.float32)
        for term in sorted(set(tokenize(query))):  # sorted: the per-row summation order never depends on the query
            df = self._df.get(term, 0)
            if df == 0:
                continue
            rows = np.frombuffer(self._rows[term], dtype=np.int64)
            tf = np.frombuffer(self._tfs[term], dtype=np.float32).astype(np.float64)
            idf = math.log(1.0 + (self.n_live - df + 0.5) / (df + 0.5))
            out[rows] += idf * tf * (self.k1 + 1.0) / (tf + self.k1 * (1.0 - self.b + self.b * dl[rows] / avg))
        if self._dead:
            out[list(self._dead)] = 0.0
        if mask is not None:
            out[~mask[:n]] = 0.0
        return out

    def search(self, query: str, depth: int, mask: np.ndarray | None = None) -> Hits:
        return top_rows(self.scores(query, mask), depth, floor=0.0)


class VectorIndex:
    """Normalised embeddings in a growable matrix, searched exactly ("flat") or through FAISS HNSW ("hnsw").

    Vectors are rounded through fp16 on the way in, matching DenseRetriever, so a store and its reload agree.
    With HNSW, `add` only stores a vector; `commit` links the stored-but-unlinked rows into the graph. Until
    then those rows are searched exactly, so a deferred commit costs query time, never recall of new notes.
    """

    def __init__(self, kind: str = "flat", hnsw_m: int = 32, ef_construction: int = 200, ef_search: int = 128):
        if kind not in ("flat", "hnsw"):
            raise ValueError(f"unknown vector index kind {kind!r}; expected 'flat' or 'hnsw'")
        self.kind = kind
        self.hnsw_m, self.ef_construction, self.ef_search = hnsw_m, ef_construction, ef_search
        self._emb = np.zeros((0, 0), dtype=np.float32)
        self.n = 0
        self._ann = None
        self.committed = 0  # rows [0, committed) are in the HNSW graph
        self.since_rebuild = 0  # rows linked incrementally since the graph was last built from scratch

    @property
    def matrix(self) -> np.ndarray:
        return self._emb[: self.n]

    @property
    def pending(self) -> int:
        return self.n - self.committed if self.kind == "hnsw" else 0

    def add(self, vecs: np.ndarray) -> int:
        """Stores rows and returns the first new row number."""
        vecs = np.atleast_2d(vecs).astype(np.float16).astype(np.float32)
        first, need = self.n, self.n + len(vecs)
        if self._emb.shape[1] == 0:
            self._emb = np.zeros((max(1024, need), vecs.shape[1]), dtype=np.float32)
        elif vecs.shape[1] != self._emb.shape[1]:
            raise ValueError(f"embedding width {vecs.shape[1]} does not match the index width {self._emb.shape[1]}")
        if need > len(self._emb):
            grown = np.zeros((max(need, 2 * len(self._emb)), self._emb.shape[1]), dtype=np.float32)
            grown[: self.n] = self._emb[: self.n]
            self._emb = grown
        self._emb[first:need] = vecs
        self.n = need
        return first

    def _new_graph(self):
        import faiss

        graph = faiss.IndexHNSWFlat(self._emb.shape[1], self.hnsw_m, faiss.METRIC_INNER_PRODUCT)
        graph.hnsw.efConstruction = self.ef_construction
        graph.hnsw.efSearch = self.ef_search
        return graph

    def commit(self) -> int:
        """Links every stored-but-unlinked row into the HNSW graph; returns how many (always 0 for flat)."""
        if self.kind != "hnsw" or self.committed == self.n:
            return 0
        if self._ann is None:
            self._ann = self._new_graph()
        added = self.n - self.committed
        self._ann.add(self._emb[self.committed : self.n])
        self.since_rebuild += added if self.committed else 0  # the very first bulk add is a from-scratch build
        self.committed = self.n
        return added

    def rebuild(self) -> None:
        """Builds the HNSW graph from scratch over every stored row."""
        if self.kind != "hnsw":
            return
        self._ann, self.committed, self.since_rebuild = None, 0, 0
        if self.n:
            self.commit()

    def scan(self, qvec: np.ndarray) -> np.ndarray:
        """Exact inner product of `qvec` with every stored row."""
        return self.matrix @ qvec.astype(np.float32)

    def search(self, qvec: np.ndarray, depth: int, mask: np.ndarray | None = None) -> Hits:
        if self.n == 0 or depth <= 0:
            return []
        qvec = qvec.astype(np.float32)
        if self.kind == "flat":
            sims = self.scan(qvec)
            if mask is not None:
                sims = np.where(mask[: self.n], sims, -np.inf)
            return top_rows(sims, depth)
        hits: dict[int, float] = {}
        if self._ann is not None and self.committed:
            # A masked search over-fetches and filters; HNSW has no native time filter.
            k = min(self.committed, depth * 4 if mask is not None else depth)
            scores, rows = self._ann.search(qvec.reshape(1, -1), k)
            for score, row in zip(scores[0], rows[0], strict=True):
                if row >= 0 and (mask is None or mask[row]):
                    hits[int(row)] = float(score)
        if self.committed < self.n:
            tail = self._emb[self.committed : self.n] @ qvec
            for offset, score in enumerate(tail):
                row = self.committed + offset
                if mask is None or mask[row]:
                    hits[row] = float(score)
        best = sorted(hits.items(), key=lambda item: -item[1])
        if len(best) > depth:
            kth = best[depth - 1][1]
            best = [item for item in best if item[1] >= kth]
        return best

    def search_batch(self, queries: np.ndarray, k: int) -> np.ndarray:
        """Top-k committed rows per query through the ANN graph (index-health probes); -1 pads short results."""
        if self.kind != "hnsw" or self._ann is None:
            raise RuntimeError("search_batch is the ANN path; it needs kind='hnsw' and at least one commit")
        return self._ann.search(queries.astype(np.float32), k)[1]
