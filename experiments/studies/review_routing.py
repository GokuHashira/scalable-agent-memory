"""Review point 1: is routing still an open question? AgentIR's BM25-margin rule vs the session-concentration signal,
on every dataset and memory size we have, at equal turn recall (reader-free) and at equal accuracy.

Uses the cascade reports written by the main pipeline (mem27.retrieval.skip_cascade; thresholds tuned on dev, scored
on test) and its signal functions for the accuracy-level check (BM25's answer when the encoder is skipped, dense's
answer otherwise; paired bootstrap against always-dense).

  python review_routing.py --runs runs --results results --data data --out results/review_routing.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["src", "."]
from mem27.retrieval.skip_cascade import bm25_margin, session_concentration  # noqa: E402

DATASETS = [  # (name, cascade report prefix dir, label, sessions per history)
    ("lme_s", "", "LongMemEval_S", "~50"),
    ("locomo", "", "LoCoMo", "~27"),
    ("hay_k50", "novel/", "LongMemEval_M questions, 52 sessions", "52"),
    ("hay_k100", "novel/", "same, 102 sessions", "102"),
    ("hay_k200", "novel/", "same, 202 sessions", "202"),
    ("hay_kall", "novel/", "same, full M history", "~475"),
]


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def pol(rep: dict, name_start: str) -> dict | None:
    return next((p for p in rep["policies"] if p["policy"].startswith(name_start)), None)


def fmt(p: dict | None, primary: str) -> str:
    if not p:
        return "–"
    m = p[primary]
    return f"{p['skip_rate'] * 100:.0f}% skipped, {m['delta_vs_full'] * 100:+.1f} [{m['ci'][0] * 100:+.1f}, {m['ci'][1] * 100:+.1f}]"


def curve_gap(rep: dict) -> tuple[float, int, int]:
    """Mean over skip rates of (bm25_margin recall − session_concentration recall); # rates where each wins."""
    key = rep["primary"]
    ka = {round(float(x["skip_rate"]), 1): x[key] for x in rep["curves"]["bm25_margin"]}
    kb = {round(float(x["skip_rate"]), 1): x[key] for x in rep["curves"]["session_concentration"]}
    common = sorted(set(ka) & set(kb) - {0.0, 1.0})
    d = [ka[r] - kb[r] for r in common]
    return (float(np.mean(d)) if d else float("nan"), sum(x > 1e-9 for x in d), sum(x < -1e-9 for x in d))


def tuned(rep: dict, signal: str, loss: str) -> dict | None:
    return next((p for p in rep["policies"] if p["policy"].startswith(signal) and f"loss <= {loss})" in p["policy"]), None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, res, data = Path(a.runs), Path(a.results), Path(a.data)
    L = ["# Review point 1: is encoder-skipping still an open question?", "",
         "BM25 first, falling back to dense retrieval (Qwen3-Embedding-0.6B). Turn recall@20 on the test split, "
         "thresholds tuned on dev; Δ is paired against always running dense, 95% CI.", "",
         "| memory | AgentIR rule (margin ≥ 0.10) | BM25 margin, ≤1 pt loss | session concentration, ≤1 pt loss | "
         "BM25 margin, ≤2 pt loss | session concentration, ≤2 pt loss | oracle |",
         "|---|---|---|---|---|---|---|"]
    curves = []
    for ds, sub, label, _ in DATASETS:
        f = res / f"{sub}skip_cascade_{ds}_dense.json"
        if not f.exists():
            continue
        rep = json.loads(f.read_text())
        pr = rep["primary"]
        L.append(f"| {label} | {fmt(pol(rep, 'bm25_margin >= 0.1 '), pr)} | {fmt(tuned(rep, 'bm25_margin', '0.01'), pr)} | "
                 f"{fmt(tuned(rep, 'session_concentration', '0.01'), pr)} | {fmt(tuned(rep, 'bm25_margin', '0.02'), pr)} | "
                 f"{fmt(tuned(rep, 'session_concentration', '0.02'), pr)} | {fmt(pol(rep, 'oracle'), pr)} |")
        g, wa, wb = curve_gap(rep)
        curves.append((label, g, wa, wb, rep["n_test"]))
    L += ["", "Whole skip-rate curve (test): mean turn-recall@20 advantage of the BM25 margin over session concentration "
          "when both skip the same share of queries, and at how many skip rates each one is ahead.", "",
          "| memory | test questions | BM25-margin advantage (points) | rates BM25 margin ahead | rates session concentration ahead |",
          "|---|---|---|---|---|"]
    for label, g, wa, wb, n in curves:
        L.append(f"| {label} | {n} | {g * 100:+.1f} | {wa} | {wb} |")

    # accuracy-level check (LongMemEval_S, LoCoMo): BM25 answer when skipped, dense answer otherwise
    L += ["", "## At equal accuracy (end to end, test split)", "",
          "Same policies, scored by answer accuracy: the BM25 run's answer when the encoder is skipped, the dense run's "
          "answer otherwise. Thresholds are the dev-tuned ones from the recall table (≤2 pt recall loss).", "",
          "| dataset | policy | encodings skipped | accuracy | Δ vs always dense [95% CI] |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for ds in ("lme_s", "locomo"):
        rep = json.loads((res / f"skip_cascade_{ds}_dense.json").read_text())
        thr = rep["dev_tuned_thresholds"]
        qs = {q["question_id"]: q for q in jl(data / ds / "questions.jsonl")}
        cb = {b["question_id"]: b for b in jl(runs / f"bm25-{ds}-seed0-warm" / "bundles.jsonl")}
        ca = {r["question_id"]: float(r["judge"]["correct"]) for r in jl(runs / f"bm25-{ds}-seed0-warm" / "answers.jsonl") if r.get("judge")}
        fa = {r["question_id"]: float(r["judge"]["correct"]) for r in jl(runs / f"dense-{ds}-seed0-warm" / "answers.jsonl") if r.get("judge")}
        ids = [q for q in qs if qs[q].get("split") == "test" and q in cb and q in ca and q in fa]
        base = np.array([fa[q] for q in ids])
        bm = np.array([bm25_margin(cb[q]) for q in ids])
        sc = np.array([session_concentration(cb[q]) for q in ids])
        pols = [("AgentIR rule (margin ≥ 0.10)", bm >= 0.10)]
        for sig, arr in (("bm25_margin", bm), ("session_concentration", sc)):
            t = thr.get(sig, {})
            t2 = t.get("0.02") if isinstance(t, dict) else None
            if t2 is not None and np.isfinite(t2):
                pols.append((f"{sig} ≥ {t2:.3g} (dev-tuned)", arr >= t2))
        pols.append(("oracle (BM25 answer when it is right)", np.array([ca[q] >= fa[q] for q in ids])))
        for name, skip in pols:
            served = np.where(skip, [ca[q] for q in ids], base)
            d = served - base
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            L.append(f"| {ds} | {name} | {skip.mean() * 100:.0f}% | {served.mean() * 100:.1f} | "
                     f"{d.mean() * 100:+.1f} [{np.percentile(bs, 2.5) * 100:+.1f}, {np.percentile(bs, 97.5) * 100:+.1f}] |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
