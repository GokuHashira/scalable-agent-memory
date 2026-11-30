"""Skip-the-encoder cascades, scored offline from existing run directories (reader-free).

A cascade serves the cheap plan's bundle (BM25, no query embedding) when a confidence signal computed from the
BM25 result alone clears a threshold, and otherwise falls back to the full plan (dense or hybrid). The question
is how many query encodings a signal saves at equal evidence recall.

Signals
  bm25_margin            AgentIR's rule: c(q) = (s0 - s1) / s0 over the top two BM25 scores (skip when c >= 0.10).
  session_concentration  share of the top-10 BM25 notes that come from the single most frequent session.

For each signal the threshold is chosen on the dev split as the one that skips the most encodings while losing at
most `tolerance` of the primary metric there, and is then scored once on the test split with a paired bootstrap
against always running the full plan. Three references bound the result: the fixed AgentIR threshold, an oracle
that skips exactly when the cheap bundle is at least as good, and skipping at random at the same rate.

  python scripts/skip_cascade.py --cheap runs/bm25-lme_s-seed0-warm --full runs/dense-lme_s-seed0-warm \
      --questions data/lme_s_raw/questions.jsonl --out docs/final/skip_cascade_dense
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from mem27.data.longmemeval import stratified_split
from mem27.eval.bootstrap import paired_bootstrap
from mem27.retrieval import ids
from mem27.retrieval.metrics import session_recall, turn_recall
from mem27.schema import Question, load_questions, read_jsonl

METRICS = ("session_recall@5", "session_recall@20", "turn_recall@20")
AGENTIR_TAU = 0.10
TOLERANCES = (0.0, 0.01, 0.02)


def bm25_margin(bundle: dict[str, Any]) -> float:
    """AgentIR confidence c(q) = (s0 - s1) / s0; 1 when BM25 returns a single note, 0 when it returns none."""
    scores = bundle["scores"]
    if not scores or scores[0] <= 0:
        return 0.0
    if len(scores) == 1:
        return 1.0
    return (scores[0] - scores[1]) / scores[0]


def session_concentration(bundle: dict[str, Any], top: int = 10) -> float:
    """Share of the top BM25 notes that belong to the most frequent session among them."""
    sessions = [ids.session_key_of_note(nid) for nid in bundle["note_ids"][:top]]
    return max(Counter(sessions).values()) / len(sessions) if sessions else 0.0


SIGNALS: dict[str, Callable[[dict[str, Any]], float]] = {
    "bm25_margin": bm25_margin,
    "session_concentration": session_concentration,
}


def _metrics(bundle: dict[str, Any], question: Question) -> dict[str, float]:
    ranked = bundle["note_ids"]
    return {
        "session_recall@5": session_recall(ranked, question, 5),
        "session_recall@20": session_recall(ranked, question, 20),
        "turn_recall@20": turn_recall(ranked, question, 20),
    }


def load_table(cheap_dir: Path, full_dir: Path, questions: list[Question], split: dict[str, str]) -> dict[str, Any]:
    """Per-question arrays for the questions that have gold sessions and gold turns (abstention has neither)."""
    cheap = {b["question_id"]: b for b in read_jsonl(cheap_dir / "bundles.jsonl")}
    full = {b["question_id"]: b for b in read_jsonl(full_dir / "bundles.jsonl")}
    scored = [q for q in questions if q.gold_session_ids and q.gold_note_ids and not ids.is_abstention(q.question_id)]
    missing = [q.question_id for q in scored if q.question_id not in cheap or q.question_id not in full]
    if missing:
        raise ValueError(f"{len(missing)} questions lack a bundle in {cheap_dir} or {full_dir}, e.g. {missing[:3]}")
    table: dict[str, Any] = {
        "question_id": [q.question_id for q in scored],
        "split": np.array([split[q.question_id] for q in scored]),
        "encode_ms": np.array([full[q.question_id]["latency_ms"]["stages"].get("encode_query", 0.0) for q in scored]),
        "cheap_ms": np.array([cheap[q.question_id]["latency_ms"]["total"] for q in scored]),
        "full_ms": np.array([full[q.question_id]["latency_ms"]["total"] for q in scored]),
    }
    for name, signal in SIGNALS.items():
        table[name] = np.array([signal(cheap[q.question_id]) for q in scored])
    per_cheap = [_metrics(cheap[q.question_id], q) for q in scored]
    per_full = [_metrics(full[q.question_id], q) for q in scored]
    for metric in METRICS:
        table[f"cheap:{metric}"] = np.array([row[metric] for row in per_cheap])
        table[f"full:{metric}"] = np.array([row[metric] for row in per_full])
    return table


def served(table: dict[str, Any], skip: np.ndarray, metric: str) -> np.ndarray:
    return np.where(skip, table[f"cheap:{metric}"], table[f"full:{metric}"])


def tune_threshold(table: dict[str, Any], signal: str, primary: str, tolerance: float) -> float:
    """Largest-skip threshold on dev whose mean primary-metric loss stays within `tolerance` (inf = never skip)."""
    dev = table["split"] == "dev"
    values, full_mean = table[signal][dev], table[f"full:{primary}"][dev].mean()
    best_tau, best_rate = float("inf"), 0.0
    for tau in sorted(set(values.tolist())):
        skip = values >= tau
        loss = full_mean - np.where(skip, table[f"cheap:{primary}"][dev], table[f"full:{primary}"][dev]).mean()
        if loss <= tolerance + 1e-12 and skip.mean() > best_rate:
            best_tau, best_rate = tau, float(skip.mean())
    return best_tau


def score(table: dict[str, Any], skip: np.ndarray, rows: np.ndarray, label: str) -> dict[str, Any]:
    """Skip rate, latency and paired recall differences against always running the full plan, on `rows`."""
    chosen = skip[rows]
    result: dict[str, Any] = {
        "policy": label,
        "n": int(rows.sum()),
        "skip_rate": float(chosen.mean()),
        "mean_latency_ms": float(np.where(chosen, table["cheap_ms"][rows], table["full_ms"][rows]).mean()),
        "encode_ms_saved_per_query": float((table["encode_ms"][rows] * chosen).mean()),
    }
    for metric in METRICS:
        full = table[f"full:{metric}"][rows]
        mixed = served(table, skip, metric)[rows]
        paired = paired_bootstrap(mixed, full)
        rate = result["skip_rate"]
        result[metric] = {
            "value": float(mixed.mean()),
            "delta_vs_full": paired["delta"],
            "ci": [paired["ci_lo"], paired["ci_hi"]],
            "verdict": paired["verdict"],
            # What skipping the same share of queries at random would score: the bar a signal has to clear.
            "random_at_same_rate": float(rate * table[f"cheap:{metric}"][rows].mean() + (1 - rate) * full.mean()),
        }
    return result


def analyse(table: dict[str, Any], primary: str = "turn_recall@20") -> dict[str, Any]:
    test = table["split"] == "test"
    everyone = np.ones(len(test), dtype=bool)
    policies = [
        score(table, ~everyone, test, "always full"),
        score(table, everyone, test, "always cheap"),
        score(table, table[f"cheap:{primary}"] >= table[f"full:{primary}"], test, f"oracle on {primary}"),
        score(table, table["bm25_margin"] >= AGENTIR_TAU, test, f"bm25_margin >= {AGENTIR_TAU} (AgentIR)"),
    ]
    thresholds: dict[str, dict[str, float]] = {}
    for signal in SIGNALS:
        thresholds[signal] = {}
        for tolerance in TOLERANCES:
            tau = tune_threshold(table, signal, primary, tolerance)
            thresholds[signal][str(tolerance)] = tau
            label = f"{signal} >= {tau:.4g} (dev-tuned, loss <= {tolerance})"
            policies.append(score(table, table[signal] >= tau, test, label))
    curves = {}
    for signal in SIGNALS:  # descriptive trade-off on test: skip the most confident share of queries
        order = np.argsort(-table[signal][test], kind="stable")
        points = []
        for share in np.linspace(0.0, 1.0, 11):
            skip = np.zeros(int(test.sum()), dtype=bool)
            skip[order[: int(round(share * len(order)))]] = True
            mixed = np.where(skip, table[f"cheap:{primary}"][test], table[f"full:{primary}"][test])
            points.append({"skip_rate": float(skip.mean()), primary: float(mixed.mean())})
        curves[signal] = points
    return {
        "primary": primary,
        "n_dev": int((~test).sum()),
        "n_test": int(test.sum()),
        "dev_tuned_thresholds": thresholds,
        "policies": policies,
        "curves": curves,
    }


def to_markdown(report: dict[str, Any], cheap: str, full: str) -> str:
    primary = report["primary"]
    lines = [
        f"# Skipping the query encoder: {cheap} vs {full}",
        "",
        f"Cheap plan `{cheap}`, full plan `{full}`. Thresholds tuned on {report['n_dev']} dev questions, scored on "
        f"{report['n_test']} test questions with gold evidence. Δ is the paired difference against always running "
        "the full plan, with a 95% bootstrap CI (10,000 resamples). *Random* is the recall expected from skipping "
        "the same share of queries at random.",
        "",
        f"| policy | encodings skipped | {primary} | Δ vs full [95% CI] | random | Δ session recall@20 | mean ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["policies"]:
        main, sess = row[primary], row["session_recall@20"]
        lines.append(
            f"| {row['policy']} | {row['skip_rate']:.1%} | {main['value']:.3f} | "
            f"{main['delta_vs_full']:+.3f} [{main['ci'][0]:+.3f}, {main['ci'][1]:+.3f}] | "
            f"{main['random_at_same_rate']:.3f} | {sess['delta_vs_full']:+.3f} | {row['mean_latency_ms']:.1f} |"
        )
    lines += ["", f"## {primary} when the most confident share of queries skips the encoder (test)", ""]
    shares = [f"{p['skip_rate']:.0%}" for p in next(iter(report["curves"].values()))]
    lines += ["| signal | " + " | ".join(shares) + " |", "|---|" + "---|" * len(shares)]
    for signal, points in report["curves"].items():
        lines.append(f"| {signal} | " + " | ".join(f"{p[primary]:.3f}" for p in points) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Score encoder-skipping cascades from existing runs.")
    parser.add_argument("--cheap", required=True, help="run directory of the plan that needs no query embedding")
    parser.add_argument("--full", required=True, help="run directory of the plan to fall back to")
    parser.add_argument("--questions", required=True)
    parser.add_argument("--split-from", default=None, help="questions.jsonl holding the dev/test split")
    parser.add_argument("--primary", default="turn_recall@20", choices=METRICS)
    parser.add_argument("--out", required=True, help="output prefix; writes <out>.md and <out>.json")
    args = parser.parse_args(argv)
    questions = load_questions(args.questions)
    if args.split_from:
        split = {row["question_id"]: row["split"] for row in read_jsonl(args.split_from)}
    else:  # the evaluation conversion's split is a pure function of question ids and types, so recompute it
        split = stratified_split(questions, n_dev=round(0.2 * len(questions)), seed=0)
    table = load_table(Path(args.cheap), Path(args.full), questions, split)
    report = analyse(table, args.primary)
    report.update({"cheap": args.cheap, "full": args.full, "questions": args.questions})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{out}.json").write_text(json.dumps(report, indent=2))
    Path(f"{out}.md").write_text(to_markdown(report, Path(args.cheap).name, Path(args.full).name))
    print(Path(f"{out}.md").read_text())
    return report
