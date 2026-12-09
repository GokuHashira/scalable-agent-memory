"""All-Mem on the frozen setup: our from-paper reimplementation (allmem/allmem.py) with the project's embedder,
a counted writer LLM, full histories, and evidence bundles in the shared contract.

What changes relative to allmem/run_allmem.py, and nothing else:
  * The memory bank is built once per history from every turn, with the frozen embedder instead of bge-base
    (allmem.embed_texts is redirected to it) and the writer model served on the job's endpoint.
  * The run stops at retrieval: for each question it writes the materialised evidence turns as a bundle under the
    shared budget (2,048 tokens, 20 turns). Answering and judging are done by the project's reader and judge, the
    same as for every other system, instead of All-Mem's own short reader and self-judge.
  * Every LLM call, LLM token, embedded text and link is counted and reported per ingested turn.
  * Two retrieval settings are written from the same memory bank: `allmem` (the paper's setting, at most 10
    anchors) and `allmem_k20` (20 anchors, matching the 20-turn evidence budget of the simple plans).

The All-Mem algorithm itself (online writing, batched diagnosis, gated split / merge / update, typed-link
retrieval) is untouched; its deviations from the paper are documented in allmem/allmem.py.

  python scripts/run_allmem_frozen.py --dataset data/locomo --base-url http://127.0.0.1:8001/v1 \
      --out runs/allmem-locomo
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from mem27.baselines.common import CostLLM, CountingEncoder, load_histories, make_bundle, per_turn, turn_text
from mem27.retrieval.encoder import make_encoder
from mem27.schema import Note, truncate_text, write_jsonl

PLAN = "allmem"
# All-Mem's own retrieval returns at most `anchor_k` = 10 turns when no version or sibling links exist, half of
# what the simple plans are allowed. The budget-matched setting gives it the same 20-turn allowance.
BUDGET_MATCHED = "allmem_k20"


def _unit(vector: np.ndarray) -> np.ndarray:
    return vector / max(float(np.linalg.norm(vector)), 1e-9)


def _links(bank: Any) -> int:
    return sum(
        len(u.ver_links) + len(u.sib_links) + len(u.sem_links) + (1 if u.prev else 0) for u in bank.units.values()
    )


def run_history(
    history: str,
    notes: list[Note],
    questions: list[dict[str, Any]],
    llm: CostLLM,
    encoder: CountingEncoder,
    cfg: Any,
    settings: dict[str, Any],
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Builds one history's memory bank once and retrieves for each question under every retrieval setting."""
    import allmem.allmem as am

    scoped = llm.scoped()
    texts = [turn_text(n) for n in notes]
    note_text = {n.note_id: text for n, text in zip(notes, texts, strict=True)}
    # All-Mem prefixes the role itself; the text handed over already carries the speaker, so the role is blank.
    rows = [{"note_id": n.note_id, "role": "", "text": text, "ts": n.ts} for n, text in zip(notes, texts, strict=True)]
    embedded_before = encoder.texts_here()
    began = time.perf_counter()
    turn_embs = encoder.encode_passages(texts)
    stats: dict[str, int] = defaultdict(int)
    bank = am.build_bank(rows, turn_embs, scoped, cfg, stats)
    build_seconds = time.perf_counter() - began
    usage = scoped.usage.snapshot()
    cost = {
        **usage,
        "embedded_texts": encoder.texts_here() - embedded_before,
        "links": _links(bank),
        "build_seconds": build_seconds,
    }
    bundles: dict[str, list[dict[str, Any]]] = {name: [] for name in settings}
    for question in questions:
        qz = _unit(encoder.encode_queries([question["question"]])[0].astype(np.float32))
        for name, setting in settings.items():
            began = time.perf_counter()
            units = am.retrieve(bank, qz, setting)
            passages, evidence = am.materialize_evidence(units, note_text, setting)
            if not passages and units:
                # All-Mem returns nothing when its first turn alone exceeds the budget; keep that turn, cut to
                # the budget, as the simple plans do, so a non-empty retrieval never yields empty evidence.
                first = units[0].evidence[0]
                passages, evidence = [truncate_text(note_text[first], setting.max_context_tokens)], [first]
            score_of = {nid: float(u.z @ qz) for u in units for nid in u.evidence}
            bundles[name].append(
                make_bundle(
                    question["question_id"],
                    name,
                    evidence,
                    passages,
                    [score_of.get(nid, 0.0) for nid in evidence],
                    (time.perf_counter() - began) * 1000.0,
                    {"units_retrieved": len(units), "anchor_k": setting.anchor_k, "final_K": setting.final_K},
                )
            )
    info = {
        "history_id": history,
        "turns": len(notes),
        "questions": len(questions),
        "units_total": stats["n_units_total"],
        "units_visible": stats["n_units_visible"],
        "ops": {name: stats[name] for name in ("split", "merge", "update")},
        "ops_proposed_raw": {name: stats.get(f"proposed_{name}_raw", 0) for name in ("split", "merge", "update")},
        "cost": cost,
    }
    return bundles, info


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="All-Mem on the frozen setup with cost accounting.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, help="run directory for bundles.jsonl and maintenance.json")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint of the writer model")
    parser.add_argument("--model", default=None, help="served model name (default: the endpoint's first model)")
    parser.add_argument("--fake-llm", action="store_true", help="no server: every LLM reply is '{}' (tests)")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--batch-size", type=int, default=12, help="turns per diagnosis call (the reimplementation's default)")
    parser.add_argument("--concurrency", type=int, default=5, help="histories built in parallel")
    parser.add_argument("--limit-histories", type=int, default=None)
    args = parser.parse_args(argv)
    if not args.fake_llm and not args.base_url:
        parser.error("--base-url is required unless --fake-llm is given")

    import allmem.allmem as am

    dataset, out = Path(args.dataset), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(Path(args.config).read_text())
    encoder = CountingEncoder(make_encoder(args.encoder, config))
    am.embed_texts = lambda texts, query=False: (  # the frozen embedder replaces bge-base inside All-Mem
        encoder.encode_queries(texts) if query else encoder.encode_passages(texts)
    )
    llm = CostLLM(args.base_url, args.model, cache=out / "llm_cache.sqlite", fake=args.fake_llm)
    cfg = am.AllMemConfig(
        batch_size=args.batch_size,
        max_context_tokens=config["budget_tokens"],
        max_evidence_turns=config["max_results"],
        model=llm.model,
    )
    matched = dataclasses.replace(
        cfg, anchor_k=config["max_results"], final_K=config["max_results"], expand_L=4 * config["max_results"]
    )
    settings = {PLAN: cfg, BUDGET_MATCHED: matched}
    notes, questions = load_histories(dataset)
    histories = sorted(notes)[: args.limit_histories]
    print(f"{len(histories)} histories, writer {llm.model}, encoder {encoder.name}", flush=True)
    results: dict[str, tuple[list[dict[str, Any]], dict[str, Any]]] = {}
    lock = threading.Lock()

    def work(history: str) -> None:
        bundles, info = run_history(history, notes[history], questions.get(history, []), llm, encoder, cfg, settings)
        with lock:
            results[history] = (bundles, info)
            cost = info["cost"]
            print(
                f"{time.strftime('%H:%M:%S')} {history}: {info['turns']} turns, {cost['llm_calls']:.0f} LLM calls, "
                f"{cost['llm_prompt_tokens'] + cost['llm_completion_tokens']:.0f} LLM tokens, "
                f"{cost['build_seconds']:.0f}s, ops {info['ops']}",
                flush=True,
            )

    began = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(work, histories))
    wall = time.perf_counter() - began

    # The paper setting goes to <out>/bundles.jsonl; the budget-matched one to a sibling run directory.
    run_dirs = {PLAN: out, BUDGET_MATCHED: out.with_name(out.name.replace(PLAN, BUDGET_MATCHED, 1))}
    if run_dirs[BUDGET_MATCHED] == out:
        run_dirs[BUDGET_MATCHED] = out.with_name(f"{out.name}_k20")
    for name, run_dir in run_dirs.items():
        write_jsonl(run_dir / "bundles.jsonl", [b for h in histories for b in results[h][0][name]])
    infos = [results[h][1] for h in histories]
    turns = sum(info["turns"] for info in infos)
    total = {name: sum(info["cost"][name] for info in infos) for name in infos[0]["cost"]}
    report = {
        "system": "All-Mem (from-paper reimplementation, allmem/allmem.py)",
        "dataset": dataset.name,
        "writer_model": llm.model,
        "encoder": encoder.name,
        "histories": len(histories),
        "turns": turns,
        "questions": sum(info["questions"] for info in infos),
        "wall_seconds": wall,
        "total": total,
        "per_turn": per_turn(total, turns),
        "config": {
            "batch_size": cfg.batch_size,
            "theta": cfg.theta,
            "max_ops_per_history": cfg.max_ops_per_history,
            "anchor_k": cfg.anchor_k,
            "expand_L": cfg.expand_L,
            "expand_H": cfg.expand_H,
            "final_K": cfg.final_K,
            "max_context_tokens": cfg.max_context_tokens,
            "max_evidence_turns": cfg.max_evidence_turns,
        },
        "per_history": infos,
    }
    for run_dir in run_dirs.values():  # one memory bank serves both settings, so the cost is the same
        (run_dir / "maintenance.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"turns": turns, "wall_seconds": round(wall, 1), **report["per_turn"]}, indent=2), flush=True)
    return report
