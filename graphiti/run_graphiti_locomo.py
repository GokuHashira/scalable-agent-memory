"""Graphiti on LoCoMo, per-HISTORY (ingest each conversation's whole history ONCE,
then answer all of its questions against that one in-memory graph).

LoCoMo has 10 histories shared by ~1,500 questions, so the per-question runner
(run_graphiti_100.py) would re-ingest a ~600-turn history once per question -- infeasible.
This runner ingests each history once (whole history, chronological, no gold selection -- the
K-G1 fix), records the maintenance cost per ingested turn, then loops the history's questions
doing combined hybrid search -> reader -> judge, reusing the graph.

Writer: Qwen2.5-7B (non-reasoning, clean structured output for graphiti-core) on the local
vLLM endpoint. The within-runner reader/judge are a DIAGNOSTIC quick-grade; the authoritative
numbers come from rescoring runs/analysis/graphiti_locomo/bundles.jsonl with the frozen
Qwen3-8B reader + gpt-oss-20b judge via scripts/eval_runs.py.

Outputs (runs/analysis/graphiti_locomo/):
  bundles.jsonl   -- shared EvidenceBundle contract, one row/question (for rescoring)
  detail.jsonl    -- full per-question record, checkpointed per history
  answers.jsonl   -- shared Answer schema (diagnostic Qwen2.5-7B grade)
  maintenance.jsonl -- one row per ingested history (cost)
  agg.json        -- aggregates

Usage (run via srun on the compute node, reaches localhost:8000):
  .venv_graphiti/bin/python graphiti/run_graphiti_locomo.py \
      --concurrency 8 --num-results 20 --base-url http://localhost:8000/v1 \
      --model Qwen/Qwen2.5-7B-Instruct --resume
"""
from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("EMBEDDING_DIM", "768")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/fs/gamma-projects/audio/kajayaku/agents")
DATA = ROOT / "data" / os.environ.get("GRAPHITI_DS", "locomo")
OUTDIR = ROOT / "runs" / "analysis" / os.environ.get("GRAPHITI_OUT", "graphiti_locomo")
BUNDLES = OUTDIR / "bundles.jsonl"
DETAIL = OUTDIR / "detail.jsonl"
ANSWERS = OUTDIR / "answers.jsonl"
MAINT = OUTDIR / "maintenance.jsonl"
AGG = OUTDIR / "agg.json"

_CFG: dict = {}
_EMBEDDER = None
_RERANKER = None
_HCLIENT = None


def _worker_init(cfg, counter, lock):
    global _CFG, _EMBEDDER, _RERANKER, _HCLIENT
    import sys
    sys.path.insert(0, str(ROOT / "graphiti"))
    import httpx
    from sentence_transformers import SentenceTransformer
    from local_clients import LocalSTEmbedder, LocalCosineReranker, EMBED_MODEL, EMBED_DIM
    _CFG = cfg
    with lock:
        idx = counter.value
        counter.value += 1
    gpus = cfg.get("embed_gpus", [2, 3])
    device = f"cuda:{gpus[idx % len(gpus)]}" if gpus else "cpu"

    class PinnedEmbedder(LocalSTEmbedder):
        def __init__(self, dev):
            self.model = SentenceTransformer(EMBED_MODEL, device=dev)
            self.dim = EMBED_DIM

    try:
        _EMBEDDER = PinnedEmbedder(device)
    except Exception:  # noqa: BLE001
        _EMBEDDER = PinnedEmbedder("cpu")
    _RERANKER = LocalCosineReranker(_EMBEDDER)
    _HCLIENT = httpx.Client()


async def _ingest_and_answer(hid, turns, qs, args):
    import sys
    sys.path.insert(0, str(ROOT / "graphiti"))
    import time as _time
    from run_graphiti import (parse_ts, chat, ensure_fts_loaded,
                              create_fts_indices, rebuild_fts_indices)
    from local_clients import make_llm_client
    from graphiti_core import Graphiti
    from graphiti_core.driver.kuzu_driver import KuzuDriver
    from graphiti_core.nodes import EpisodeType
    from graphiti_core.search.search_config_recipes import COMBINED_HYBRID_SEARCH_RRF

    def order_key(r):
        return (r.get("metadata", {}).get("session_idx", 0), r["turn_idx"])
    eps = sorted(turns, key=order_key)
    if args["max_episodes"] and args["max_episodes"] > 0:
        eps = eps[: args["max_episodes"]]

    llm = make_llm_client(args["base_url"], args["api_key"], args["model"], args["max_tokens"])
    driver = KuzuDriver(db=":memory:")
    driver._database = None
    graphiti = Graphiti(llm_client=llm, embedder=_EMBEDDER,
                        cross_encoder=_RERANKER, graph_driver=driver)

    maint = {"history_id": hid, "n_turns": len(eps)}
    q_recs, bundles = [], []
    try:
        await graphiti.build_indices_and_constraints()
        await ensure_fts_loaded(driver)
        await create_fts_indices(driver)
        llm.n_calls = 0
        n_ok = 0
        t0 = _time.time()
        for r in eps:
            body = f"{r['role']}: {r['text']}" if r.get("role") else r["text"]
            if len(body) > args["text_cap"]:
                body = body[: args["text_cap"]] + " ..."
            try:
                await graphiti.add_episode(
                    name=f"{hid}:{r['session_id']}:{r['turn_idx']}",
                    episode_body=body,
                    source_description="LoCoMo conversation turn",
                    reference_time=parse_ts(r["ts"]),
                    source=EpisodeType.message, group_id=hid)
                n_ok += 1
            except Exception as e:  # noqa: BLE001
                maint.setdefault("ingest_errors", 0)
                maint["ingest_errors"] += 1
        ing_s = _time.time() - t0
        maint.update({
            "n_episodes_ingested": n_ok, "ingest_seconds": round(ing_s, 2),
            "n_llm_calls_ingest": llm.n_calls,
            "ingest_prompt_tokens": getattr(llm, "prompt_tokens", 0),
            "ingest_completion_tokens": getattr(llm, "completion_tokens", 0),
            "llm_calls_per_turn": round(llm.n_calls / max(n_ok, 1), 3),
            "prompt_tokens_per_turn": round(getattr(llm, "prompt_tokens", 0) / max(n_ok, 1), 1),
            "sec_per_turn": round(ing_s / max(n_ok, 1), 3),
        })
        await rebuild_fts_indices(driver)

        for q in qs:
            rec = {"question_id": q["question_id"], "history_id": hid,
                   "question_type": q.get("question_type"),
                   "n_turns_available": len(turns)}
            try:
                config = COMBINED_HYBRID_SEARCH_RRF.model_copy(deep=True)
                config.limit = args["num_results"]
                sr = await graphiti._search(q["question"], config=config, group_ids=[hid])
                facts = [e.fact for e in sr.edges]
                nodes = [f"{n.name}: {n.summary}".strip() for n in sr.nodes]
                episodes = [ep.content for ep in sr.episodes]
                rec["search_error"] = None
            except Exception as e:  # noqa: BLE001
                facts, nodes, episodes = [], [], []
                rec["search_error"] = f"{type(e).__name__}: {e}"
            rec["n_facts"], rec["n_nodes"], rec["n_episodes_retrieved"] = len(facts), len(nodes), len(episodes)
            ans_l = str(q["answer"]).lower()
            rec["search_hit"] = any(ans_l in str(t).lower() for t in facts + nodes + episodes)

            evidence = ([{"kind": "turn", "text": t} for t in episodes]
                        + [{"kind": "fact", "text": t} for t in facts]
                        + [{"kind": "entity", "text": t} for t in nodes])
            bundles.append({"question_id": q["question_id"], "plan": "graphiti",
                            "evidence": evidence, "meta": {"history_id": hid}})

            ctx_parts = []
            if episodes:
                ctx_parts.append("Retrieved conversation turns:\n" + "\n".join(f"- {t}" for t in episodes))
            if facts:
                ctx_parts.append("Facts:\n" + "\n".join(f"- {t}" for t in facts))
            if nodes:
                ctx_parts.append("Entities:\n" + "\n".join(f"- {t}" for t in nodes))
            ctx = "\n\n".join(ctx_parts) or "(no memory retrieved)"
            prompt = ("You are answering a question about a user's past conversations using the "
                      "retrieved memory below.\n\n" + ctx + "\n\nQuestion: " + q["question"] +
                      "\n\nAnswer concisely with just the answer. If the memory does not contain "
                      "the answer, say you don't know.")
            pred = chat(_HCLIENT, args["base_url"], args["model"], prompt, max_tokens=128)
            rec["predicted_answer"] = pred
            jp = (f"You are grading an answer. The gold answer is the reference.\nQuestion: {q['question']}\n"
                  f"Gold answer: {q['answer']}\nModel answer: {pred}\n\nDoes the model answer convey the same "
                  "information as the gold answer? Reply with exactly one word: CORRECT or WRONG.")
            verdict = chat(_HCLIENT, args["base_url"], args["model"], jp, max_tokens=5)
            rec["judge_raw"] = verdict
            rec["qa_correct"] = verdict.strip().upper().startswith("CORRECT")
            q_recs.append(rec)
    finally:
        try:
            await graphiti.close()
        except Exception:  # noqa: BLE001
            pass
    return {"maintenance": maint, "q_recs": q_recs, "bundles": bundles}


def _run_history(payload):
    hid, turns, qs = payload
    try:
        return asyncio.run(_ingest_and_answer(hid, turns, qs, _CFG))
    except Exception as e:  # noqa: BLE001
        return {"maintenance": {"history_id": hid, "fatal_error": f"{type(e).__name__}: {e}"},
                "q_recs": [], "bundles": []}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-results", type=int, default=20)
    p.add_argument("--max-episodes", type=int, default=0, help="0 = whole history")
    p.add_argument("--text-cap", type=int, default=1200)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--api-key", default="sk-local")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--embed-gpus", default="0,1,2,3")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)

    OUTDIR.mkdir(parents=True, exist_ok=True)
    questions = [json.loads(l) for l in (DATA / "questions.jsonl").open()]
    qs_by_hid = defaultdict(list)
    for q in questions:
        qs_by_hid[q["history_id"]].append(q)
    turns_by_hid = defaultdict(list)
    for line in (DATA / "notes.jsonl").open():
        r = json.loads(line)
        turns_by_hid[r["history_id"]].append(r)

    done_hids = set()
    if a.resume and MAINT.exists():
        for line in MAINT.open():
            try:
                r = json.loads(line)
                if r.get("n_episodes_ingested"):
                    done_hids.add(r["history_id"])
            except Exception:  # noqa: BLE001
                pass
        print(f"resume: {len(done_hids)} histories already ingested, skipping them")

    hids = [h for h in sorted(qs_by_hid) if h not in done_hids]
    payloads = [(h, turns_by_hid[h], qs_by_hid[h]) for h in hids]
    cfg = {"num_results": a.num_results, "max_episodes": a.max_episodes, "text_cap": a.text_cap,
           "base_url": a.base_url, "api_key": a.api_key, "model": a.model, "max_tokens": a.max_tokens,
           "embed_gpus": [int(x) for x in a.embed_gpus.split(",") if x.strip()], "concurrency": a.concurrency}

    mode = "a" if a.resume else "w"
    bf, df, af, mf = BUNDLES.open(mode), DETAIL.open(mode), ANSWERS.open(mode), MAINT.open(mode)
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    lock = ctx.Lock()
    print(f"running {len(payloads)} histories, concurrency={a.concurrency}, "
          f"num_results={a.num_results}, endpoint={a.base_url}", flush=True)
    t_start = time.time()
    with ProcessPoolExecutor(max_workers=min(a.concurrency, max(len(payloads), 1)), mp_context=ctx,
                             initializer=_worker_init, initargs=(cfg, counter, lock)) as ex:
        futs = {ex.submit(_run_history, pl): pl[0] for pl in payloads}
        for fut in as_completed(futs):
            out = fut.result()
            m = out["maintenance"]
            mf.write(json.dumps(m) + "\n"); mf.flush()
            for rec in out["q_recs"]:
                df.write(json.dumps(rec) + "\n")
                af.write(json.dumps({"question_id": rec["question_id"], "plan": "graphiti",
                                     "answer": rec.get("predicted_answer", ""),
                                     "judge": {"correct": int(bool(rec.get("qa_correct"))),
                                               "judge_model": a.model,
                                               "raw": rec.get("judge_raw", "")}}) + "\n")
            for b in out["bundles"]:
                bf.write(json.dumps(b) + "\n")
            df.flush(); af.flush(); bf.flush()
            el = time.time() - t_start
            print(f"[hist {m['history_id']}] turns={m.get('n_episodes_ingested')} "
                  f"llm/turn={m.get('llm_calls_per_turn')} ing_s={m.get('ingest_seconds')} "
                  f"nq={len(out['q_recs'])} hit={sum(r.get('search_hit',0) for r in out['q_recs'])} "
                  f"corr={sum(r.get('qa_correct',0) for r in out['q_recs'])} "
                  f"err={m.get('fatal_error')} | elapsed={el:.0f}s", flush=True)
    bf.close(); df.close(); af.close(); mf.close()

    # aggregate from detail + maintenance
    recs = [json.loads(l) for l in DETAIL.open()] if DETAIL.exists() else []
    maints = [json.loads(l) for l in MAINT.open()] if MAINT.exists() else []
    ok = [m for m in maints if m.get("n_episodes_ingested")]

    def rate(pred, pool):
        return round(sum(bool(pred(r)) for r in pool) / len(pool), 4) if pool else None
    by_type = defaultdict(list)
    for r in recs:
        by_type[r.get("question_type")].append(r)
    agg = {"dataset": "LoCoMo", "system": "graphiti", "writer": a.model,
           "n_histories_ingested": len(ok), "n_questions_scored": len(recs),
           "wall_seconds": round(time.time() - t_start, 1),
           "diagnostic_qwen25_grade": {
               "qa_accuracy": rate(lambda r: r.get("qa_correct"), recs),
               "search_hit_rate": rate(lambda r: r.get("search_hit"), recs),
               "per_type": {t: {"n": len(v), "qa": rate(lambda r: r.get("qa_correct"), v),
                                "hit": rate(lambda r: r.get("search_hit"), v)}
                            for t, v in sorted(by_type.items())}},
           "cost": {"mean_llm_calls_per_turn": round(sum(m["n_llm_calls_ingest"] for m in ok) /
                                                     max(sum(m["n_episodes_ingested"] for m in ok), 1), 3) if ok else None,
                    "mean_prompt_tokens_per_turn": round(sum(m["ingest_prompt_tokens"] for m in ok) /
                                                         max(sum(m["n_episodes_ingested"] for m in ok), 1), 1) if ok else None,
                    "total_ingest_gpu_hours": round(sum(m["ingest_seconds"] for m in ok) / 3600, 2) if ok else None,
                    "per_history": [{"history_id": m["history_id"], "turns": m["n_episodes_ingested"],
                                     "llm_calls_per_turn": m["llm_calls_per_turn"],
                                     "ingest_min": round(m["ingest_seconds"] / 60, 1)} for m in ok]},
           "note": "diagnostic grade uses the Qwen2.5-7B writer endpoint; authoritative numbers = rescore "
                   "bundles.jsonl with frozen Qwen3-8B reader + gpt-oss-20b judge via scripts/eval_runs.py"}
    AGG.write_text(json.dumps(agg, indent=2))
    print(json.dumps(agg, indent=2))
    print("wrote", AGG)


if __name__ == "__main__":
    main()
