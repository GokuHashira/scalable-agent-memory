"""A small, repeatable CPU demo of the whole pipeline, in miniature, with deterministic stand-ins.

What it does, end to end, by calling the project's own entry points (nothing here re-implements them):

  1. Writes a tiny seeded synthetic dataset (`mem27.retrieval.fixture`, the generator behind the test fixture):
     a few short conversation histories, each with a fact planted in one or two sessions, and one question per
     history whose gold turn is the planted fact. The last question is an abstention question (no gold turn).
  2. Builds the BM25 and dense indexes (`mem27.retrieval.indexing`) with the hashing stub encoder, then runs three
     retrieval plans (bm25, dense, hybrid) with `mem27.retrieval.runner`. Each writes `bundles.jsonl` in the
     shared contract; evidence is packed under the 2,048-token / 20-turn budget by `pack_to_budget`.
  3. Builds an All-Mem memory bank for every history (`mem27.baselines.allmem_frozen`) with a stand-in writer LLM:
     a local `FakeOpenAIServer` that answers every diagnosis call with "{}" (so no memory operation fires) and
     reports word counts as token usage. All-Mem writes bundles in the same contract, plus its cost counters.
  4. Scores every run without an LLM: session recall@5/@20 and turn recall@20 (`mem27.retrieval.metrics`), and a
     bootstrap 95% interval of turn recall (`mem27.eval.bootstrap`).
  5. Prints one worked question and the summary table.

Answer generation and judging are NOT run: they need a real reader and judge model, and a stand-in reader would
produce an accuracy number that means nothing. Recall is the reader-free part of the evaluation.

No GPU, no model downloads, no network (the stand-in LLM listens on 127.0.0.1). The only file fetched on a
machine that has never used it is tiktoken's cl100k_base vocabulary, used to count tokens.

  PYTHONPATH=src:. python scripts/demo.py [--out DIR] [--questions N]
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src"):  # the allmem/ package lives at the repo root, mem27 under src/
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from mem27.baselines import allmem_frozen  # noqa: E402
from mem27.baselines.common import CountingEncoder, FakeOpenAIServer  # noqa: E402
from mem27.eval.bootstrap import single_bootstrap  # noqa: E402
from mem27.retrieval import indexing, runner  # noqa: E402
from mem27.retrieval.encoder import make_encoder  # noqa: E402
from mem27.retrieval.fixture import FixtureShape, generate  # noqa: E402
from mem27.retrieval.metrics import TURN_K, evaluate, turn_recall  # noqa: E402
from mem27.schema import Question, load_notes, load_questions, read_jsonl, write_jsonl  # noqa: E402

CONFIG = ROOT / "configs" / "retrieval.yaml"
PLANS = ("bm25", "dense", "hybrid")
MEMORY = ("allmem", "allmem_k20")  # All-Mem's paper setting (<= 10 turns) and the 20-turn budget-matched one
MARKER = ".mem27_demo"  # only a directory carrying this marker is ever cleaned by a re-run
SESSIONS, TURNS = 4, 8  # per history: 4 sessions of 8 turns


def _stamp(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _prepare(out: Path) -> None:
    if out.exists() and any(out.iterdir()) and not (out / MARKER).exists():
        raise SystemExit(f"{out} is not empty and was not made by this demo; choose another --out")
    for sub in ("data", "runs"):
        shutil.rmtree(out / sub, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / MARKER).write_text("written by scripts/demo.py\n")


def write_dataset(dataset: Path, questions: int, seed: int = 0) -> tuple[int, int]:
    """The fixture generator at miniature size; returns (turn notes, questions)."""
    shape = FixtureShape(questions=questions, sessions_per_history=SESSIONS, vocab_size=300, filler_words=(6, 10))
    notes, qs = generate(n_turn_notes=questions * SESSIONS * TURNS, seed=seed, shape=shape)
    write_jsonl(dataset / "notes.jsonl", notes)
    write_jsonl(dataset / "questions.jsonl", qs)
    return sum(1 for n in notes if not n.is_session_parent), len(qs)


def run_plans(dataset: Path, runs: Path) -> dict[str, Any]:
    """Builds bm25 + dense indexes once and runs each plan; returns the passage-embedding count of the build."""
    counting = CountingEncoder(make_encoder("stub", yaml.safe_load(CONFIG.read_text())))
    saved = indexing.make_encoder, runner.make_encoder
    indexing.make_encoder = runner.make_encoder = lambda kind, config: counting  # one shared, counted encoder
    try:
        indexing.main(
            ["--dataset", str(dataset), "--plans", "bm25,dense", "--encoder", "stub", "--config", str(CONFIG)]
        )
        built = counting.texts
        for plan in PLANS:
            runner.main(
                ["--plan", plan, "--dataset", str(dataset), "--encoder", "stub", "--config", str(CONFIG),
                 "--no-warmup", "--out", str(runs / plan)]
            )  # fmt: skip
    finally:
        indexing.make_encoder, runner.make_encoder = saved
    return {"embedded_texts": built}


def run_allmem(dataset: Path, runs: Path) -> dict[str, Any]:
    """All-Mem with a stand-in writer LLM served locally; returns its maintenance report."""
    with FakeOpenAIServer(lambda messages: "{}", model="stand-in-writer") as server:
        return allmem_frozen.main(
            ["--dataset", str(dataset), "--out", str(runs / "allmem"), "--base-url", server.url,
             "--encoder", "stub", "--config", str(CONFIG), "--concurrency", "1"]
        )  # fmt: skip


def score(runs: Path, questions: list[Question]) -> dict[str, dict[str, Any]]:
    scored = [q for q in questions if q.gold_note_ids]
    table: dict[str, dict[str, Any]] = {}
    for name in (*PLANS, *MEMORY):
        bundles = list(read_jsonl(runs / name / "bundles.jsonl"))
        metrics = evaluate(bundles, questions)
        by_qid = {b["question_id"]: b for b in bundles}
        per_question = np.array([turn_recall(by_qid[q.question_id]["note_ids"], q, TURN_K) for q in scored])
        ci = single_bootstrap(per_question, n_boot=1000, seed=0)
        table[name] = {**metrics["overall"], "tokens": metrics["tokens"]["mean"], "ci": (ci["ci_lo"], ci["ci_hi"])}
        (runs / name / "retrieval_metrics.json").write_text(json.dumps(metrics, indent=2))
    return table


def _clip(text: str, width: int = 78) -> str:
    """The end of a turn, where the fixture plants its fact."""
    return text if len(text) <= width else "..." + text[-(width - 3) :]


def worked_example(runs: Path, dataset: Path, question: Question, top: int = 2) -> list[str]:
    text = {n.note_id: n.text for n in load_notes(dataset / "notes.jsonl")}
    gold = set(question.gold_note_ids)
    lines = [
        f"Question {question.question_id} ({question.question_type}): {question.question!r}  answer: {question.answer}",
        *[f"  gold turn {nid}: {_clip(text[nid])}" for nid in question.gold_note_ids],
    ]
    for name in (*PLANS, *MEMORY):
        bundle = next(b for b in read_jsonl(runs / name / "bundles.jsonl") if b["question_id"] == question.question_id)
        hit = next((i + 1 for i, nid in enumerate(bundle["note_ids"]) if nid in gold), None)
        lines.append(
            f"  {name:<11} {len(bundle['note_ids']):>2} turns, {bundle['total_tokens']:>4} tokens, "
            f"gold at rank {hit if hit else '-'}"
        )
        for nid in bundle["note_ids"][:top]:
            lines.append(f"    {'*' if nid in gold else ' '} {nid:<14} {_clip(text[nid], 64)}")
    return lines


def summary_table(table: dict[str, dict[str, Any]], plan_cost: dict, allmem_report: dict, turns: int) -> list[str]:
    per_turn = allmem_report["per_turn"]
    ops = {op: sum(h["ops"][op] for h in allmem_report["per_history"]) for op in ("split", "merge", "update")}
    lines = [
        "| run         | n | S-R@5 | S-R@20 | T-R@20 | T-R@20 95% CI | mean tokens |",
        "|-------------|---|-------|--------|--------|---------------|-------------|",
    ]
    for name, row in table.items():
        lo, hi = row["ci"]
        lines.append(
            f"| {name:<11} | {row['n']} | {row['session_recall@5']:.3f} | {row['session_recall@20']:.3f}  "
            f"| {row['turn_recall@20']:.3f}  | [{lo:.2f}, {hi:.2f}]  | {row['tokens']:>11.1f} |"
        )
    llm_tokens = per_turn["llm_prompt_tokens_per_turn"] + per_turn["llm_completion_tokens_per_turn"]
    cost_rows = [
        ("bm25 / dense / hybrid", 0.0, 0.0, plan_cost["embedded_texts"] / turns),
        ("All-Mem", per_turn["llm_calls_per_turn"], llm_tokens, per_turn["embedded_texts_per_turn"]),
    ]
    lines += [
        "",
        f"INGEST COST PER TURN  ({turns} turns; the three plans share one bm25 + one dense index)",
        "| system                | LLM calls | LLM tokens | embedded texts |",
        "|-----------------------|-----------|------------|----------------|",
        *[f"| {name:<21} | {calls:>9.3f} | {toks:>10.1f} | {texts:>14.3f} |" for name, calls, toks, texts in cost_rows],
        f"All-Mem memory operations over all histories: {ops}",
    ]
    return lines


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Small CPU demo: three retrieval plans and All-Mem on a toy dataset.")
    parser.add_argument("--out", default=None, help="output directory (default: a new temporary directory)")
    parser.add_argument("--questions", type=int, default=6, help="histories / questions (last one is abstention)")
    args = parser.parse_args(argv)
    if args.questions < 2:
        parser.error("--questions must be at least 2 (one is the abstention question)")
    out = Path(args.out) if args.out else Path(tempfile.mkdtemp(prefix="mem27_demo_"))
    began = time.perf_counter()
    _prepare(out)
    dataset, runs = out / "data" / "demo", out / "runs"

    _stamp(f"1/4 writing the toy dataset to {dataset}")
    turns, n_questions = write_dataset(dataset, args.questions)
    questions = load_questions(dataset / "questions.jsonl")
    print(f"    {n_questions} histories x {SESSIONS} sessions x {TURNS} turns = {turns} turns", flush=True)
    _stamp("2/4 building indexes and running plans: " + ", ".join(PLANS))
    plan_cost = run_plans(dataset, runs)
    _stamp("3/4 building All-Mem memory banks with the stand-in writer LLM")
    allmem_report = run_allmem(dataset, runs)
    _stamp("4/4 scoring retrieval (no reader, no judge)")
    table = score(runs, questions)

    with_gold = [q for q in questions if q.gold_note_ids]
    example = next((q for q in with_gold if len(q.gold_note_ids) > 1), with_gold[0])  # prefer a multi-session one
    summary = [
        "",
        "=" * 100,
        "WORKED EXAMPLE  (* = gold turn; each run's top 2 evidence turns, ends of turns shown)",
        *worked_example(runs, dataset, example),
        "",
        "RETRIEVAL RECALL  (abstention question excluded; S = session, T = turn; tiny n, so wide intervals)",
        *summary_table(table, plan_cost, allmem_report, turns),
        "",
        "Not shown: answer accuracy (needs a real reader and judge model); real embeddings (stub hashing encoder);",
        "real All-Mem memory operations (stand-in writer LLM; token counts are word counts from the stand-in).",
        f"Outputs: {out}   runtime: {time.perf_counter() - began:.1f}s",
        "=" * 100,
    ]
    text = "\n".join(summary)
    print(text, flush=True)
    (out / "summary.txt").write_text(text + "\n")
    return {"out": out, "table": table, "allmem": allmem_report, "summary": text, "runs": runs}


if __name__ == "__main__":
    main()
