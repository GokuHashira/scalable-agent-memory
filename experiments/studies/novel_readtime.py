"""N2 (new experiment): spend the LLM at read time instead of write time.

LLM-maintained memories (Mem0, A-Mem, All-Mem) call the writer for every ingested turn, so their cost grows with
history length whether or not anything is ever asked. The alternative spends the same model once per question:

  rt_hybrid   no LLM. BM25 + dense (Qwen3-Embedding-0.6B) over the history's turns, RRF (k = 60). The baseline.
  rt_expand   one LLM call writes 3 search queries and a hypothetical answer (HyDE); every query plus the
              original question is run through BM25 and dense, and all lists are fused with RRF.
  rt_rerank   one LLM call reads the top-40 hybrid candidates (each cut to 96 tokens, with its session date) and
              lists the turns needed to answer; those go first, then the rest of the hybrid order.
  rt_both     rt_expand candidates, then rt_rerank over them (two LLM calls).

Every variant writes runs/<variant>-<dataset>/bundles.jsonl under the shared budget (2,048 tokens, 20 turns), so
the shared reader and judge score it like any other run, plus readtime_cost.json with LLM calls and tokens per
question. Comparing those tokens with the writer tokens per ingested turn in the memory systems'
maintenance.json gives the break-even number of questions per history.

  python novel_readtime.py --data data/lme_m_20 --endpoint http://127.0.0.1:8001/v1 --emb runs/_emb/qwen_lme_m_20
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path[:0] = ["src", ".", "scripts"]
from mem27.eval.common import NoteIndex  # noqa: E402
from mem27.eval.embed import EmbCache  # noqa: E402
from mem27.eval.llm import ChatLLM  # noqa: E402
from mem27.eval.packing import pack  # noqa: E402
from mem27.records import Question, read_jsonl, write_jsonl  # noqa: E402
from harness_ref_retrieve import rrf, tok  # noqa: E402

NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
EXPAND = """You help search a person's long chat history with an assistant. Write search queries that would find the past conversation turns needed to answer the question below. Cover different wordings, the specific entities involved, and any sub-facts the answer depends on (for counting or comparison questions, one query per item). Also write a short hypothetical passage, phrased like something the user might have said in a past chat, that would contain the answer.

Question (asked on {date}): {question}

Return only JSON: {{"queries": ["...", "...", "..."], "hypothetical": "..."}}"""
RERANK = """Below is a question and {n} numbered excerpts from a person's past chats, each with its session date. Pick the excerpts needed to answer the question, most important first. Include every excerpt that supplies a needed fact (for "how many" or "which is more" questions, every item), including later updates of a fact. Pick at most 20.

Question (asked on {date}): {question}

{excerpts}

Return only JSON: {{"needed": [numbers]}}"""


def parse_json(text: str) -> dict:
    m = re.search(r"\{.*\}", text or "", re.S)
    try:
        return json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--endpoint", default=None, help="OpenAI-compatible Qwen3-8B endpoint (not needed with --embed-only)")
    ap.add_argument("--embed-only", action="store_true", help="embed and cache the corpus, then exit (run before the LLM server starts)")
    ap.add_argument("--emb", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--variants", nargs="+", default=["rt_hybrid", "rt_expand", "rt_rerank", "rt_both"])
    ap.add_argument("--query-prefix", required=True)
    ap.add_argument("--rerank-depth", type=int, default=40)
    ap.add_argument("--suffix", default="", help="run-name suffix, e.g. _d80 -> runs/rt_rerank_d80-<dataset>")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--xrerank-model", default="BAAI/bge-reranker-v2-m3", help="cross-encoder for rt_xrerank")
    a = ap.parse_args()
    data = Path(a.data)
    qs = read_jsonl(data / "questions.jsonl", Question)
    idx = NoteIndex(data / "notes.jsonl", keep_text=True)
    turns = {h: [n for n in ids if idx.meta[n][2] >= 0] for h, ids in idx.by_history.items()}
    emb = EmbCache(a.emb, model_name="Qwen/Qwen3-Embedding-0.6B", max_seq_length=2048)
    print("[embed]", emb.add([idx.text[n] for ids in turns.values() for n in ids]), flush=True)
    if a.embed_only:
        return
    from rank_bm25 import BM25Okapi

    bm25 = {h: BM25Okapi([tok(idx.text[n]) or ["_"] for n in ids]) for h, ids in turns.items()}
    mats = {h: emb.get([idx.text[n] for n in ids]).astype(np.float32) for h, ids in turns.items()}

    def lists(h: str, queries: list[str], passages: list[str]) -> list[list[str]]:
        ids, out = turns[h], []
        vecs = emb.encode([a.query_prefix + q for q in queries] + passages).astype(np.float32)
        for q, v in zip(queries, vecs[: len(queries)]):
            s = bm25[h].get_scores(tok(q) or ["_"])
            out.append([ids[i] for i in np.argsort(-s, kind="stable")[:100]])
            d = mats[h] @ v
            out.append([ids[i] for i in np.argsort(-d, kind="stable")[:100]])
        for v in vecs[len(queries):]:  # hypothetical passage: passage-to-passage dense search, no query prefix
            d = mats[h] @ v
            out.append([ids[i] for i in np.argsort(-d, kind="stable")[:100]])
        return out

    uses_llm = bool({"rt_expand", "rt_rerank", "rt_both"} & set(a.variants))
    llm = ChatLLM(a.endpoint, cache=Path(a.runs) / "_cache" / f"readtime.{data.name}{a.suffix}.sqlite",
                  max_workers=a.workers, extra_body=NO_THINK) if uses_llm else None
    date = lambda q: (q.question_date or "")[:10]  # noqa: E731
    base = {q.question_id: [n for n, _ in rrf(lists(q.history_id, [q.question], []))] for q in qs}

    exp_cost: dict[str, dict] = {}
    expanded: dict[str, list[str]] = {}
    if {"rt_expand", "rt_both"} & set(a.variants):
        res = llm.map([[{"role": "user", "content": EXPAND.format(date=date(q), question=q.question)}] for q in qs],
                      max_tokens=400)
        for q, r in zip(qs, res):
            j = parse_json(r.get("text", ""))
            queries = [q.question] + [s for s in j.get("queries", []) if isinstance(s, str)][:4]
            hyp = [j["hypothetical"]] if isinstance(j.get("hypothetical"), str) and j["hypothetical"] else []
            expanded[q.question_id] = [n for n, _ in rrf(lists(q.history_id, queries, hyp))]
            exp_cost[q.question_id] = {"calls": 1, "prompt_tokens": r.get("prompt_tokens") or 0,
                                       "completion_tokens": r.get("completion_tokens") or 0,
                                       "parsed": bool(j), "n_queries": len(queries) - 1}

    def rerank(order: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, dict]]:
        msgs, cands = [], []
        for q in qs:
            c = order[q.question_id][: a.rerank_depth]
            cands.append(c)
            ex = []
            for i, n in enumerate(c, 1):
                words = idx.text[n].split()
                snippet = " ".join(words[:72]) + (" ..." if len(words) > 72 else "")
                ex.append(f"[{i}] ({(idx.meta[n][5] or idx.meta[n][4])[:10]}, {idx.meta[n][3]}) {snippet}")
            msgs.append([{"role": "user", "content": RERANK.format(n=len(c), date=date(q), question=q.question,
                                                                   excerpts="\n".join(ex))}])
        res = llm.map(msgs, max_tokens=200)
        out, cost = {}, {}
        for q, c, r in zip(qs, cands, res):
            picked = []
            for x in parse_json(r.get("text", "")).get("needed", []):
                if isinstance(x, int) and 1 <= x <= len(c) and c[x - 1] not in picked:
                    picked.append(c[x - 1])
            out[q.question_id] = picked + [n for n in order[q.question_id] if n not in picked]
            cost[q.question_id] = {"calls": 1, "prompt_tokens": r.get("prompt_tokens") or 0,
                                   "completion_tokens": r.get("completion_tokens") or 0, "picked": len(picked)}
        return out, cost

    def xrerank(order: dict[str, list[str]]) -> tuple[dict[str, list[str]], dict[str, dict]]:
        """No-LLM control: a cross-encoder (bge-reranker-v2-m3) rescores the same top candidates as rt_rerank."""
        from sentence_transformers import CrossEncoder

        ce = CrossEncoder(a.xrerank_model, max_length=512)
        out, cost = {}, {}
        for q in qs:
            c = order[q.question_id][: a.rerank_depth]
            s = ce.predict([(q.question, idx.text[n]) for n in c], batch_size=64) if c else []
            top = [c[i] for i in np.argsort(-np.asarray(s), kind="stable")]
            st = set(top)
            out[q.question_id] = top + [n for n in order[q.question_id] if n not in st]
            cost[q.question_id] = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "pairs": len(c)}
        return out, cost

    orders: dict[str, tuple[dict, dict]] = {"rt_hybrid": (base, {})}
    if "rt_xrerank" in a.variants:
        orders["rt_xrerank"] = xrerank(base)
    if "rt_expand" in a.variants:
        orders["rt_expand"] = (expanded, exp_cost)
    if "rt_rerank" in a.variants:
        orders["rt_rerank"] = rerank(base)
    if "rt_both" in a.variants:
        o, c = rerank(expanded)
        orders["rt_both"] = (o, {k: {f: c[k].get(f, 0) + exp_cost[k].get(f, 0)
                                     for f in ("calls", "prompt_tokens", "completion_tokens")} for k in c})
    for v in a.variants:
        order, cost = orders[v]
        rows = []
        for q in qs:
            b = pack(order[q.question_id], idx.text, None)
            b.update({"question_id": q.question_id, "plan": v, "latency_ms": {"total": 0.0, "stages": {}},
                      "stale_flags": [False] * len(b["note_ids"]), "trace": {"llm": cost.get(q.question_id)}})
            rows.append(b)
        run = Path(a.runs) / f"{v}{a.suffix}-{data.name}"
        write_jsonl(run / "bundles.jsonl", rows)
        n = max(len(qs), 1)
        tot = {f: sum(c.get(f, 0) for c in cost.values()) for f in ("calls", "prompt_tokens", "completion_tokens")}
        (run / "readtime_cost.json").write_text(json.dumps({
            "variant": v + a.suffix, "rerank_depth": a.rerank_depth, "dataset": data.name, "questions": len(qs), "total": tot,
            "per_question": {k: x / n for k, x in tot.items()},
            "model": a.xrerank_model if v == "rt_xrerank" else (llm.model if llm else None),
            "written": time.strftime("%F %T")}, indent=2))
        print(v, json.dumps(tot), flush=True)


if __name__ == "__main__":
    main()
