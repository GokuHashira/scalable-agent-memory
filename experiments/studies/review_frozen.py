"""Review point 2: on the frozen setup, does the best plan still flip, and how noisy is the reader?

Reader noise is measured without new runs: for two plans, keep the test questions where BOTH bundles contain every
gold session (so retrieval coverage is the same) and count how often one answer is judged right and the other wrong.
A stricter version keeps only pairs whose bundles share at least 80% of their turns. Bootstrap 95% CIs.

  python review_frozen.py --runs runs --data data --out results/review_frozen.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def per_q(runs: Path, run: str) -> dict[str, dict]:
    f = runs / run / "metrics.json"
    if not f.exists():
        return {}
    return {r["question_id"]: r for r in json.loads(f.read_text())["per_question"] if r.get("split") == "test" and "correct" in r}


def ci(x: np.ndarray, rng) -> tuple[float, float]:
    s = x[rng.integers(0, len(x), (10000, len(x)))].mean(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    rng = np.random.default_rng(0)
    L = ["# Review point 2: frozen setup, plan stability and reader noise", "",
         "## How often does the reader flip when retrieval coverage is the same?", "",
         "Test split. 'Same coverage': both bundles contain every gold session. 'Near-identical': also share at least "
         "80% of their turns. Flip = one answer judged right, the other wrong.", "",
         "| dataset | plan pair | same-coverage questions | flip rate [95% CI] | near-identical pairs | flip rate |",
         "|---|---|---|---|---|---|"]
    pairs = [("dense", "hybrid"), ("dense", "bounded"), ("dense", "one_hop"), ("hybrid", "bounded")]
    extra = {"lme_s": [("dense-lme_s-seed0-warm", "vref_dense_lme_s_qwen")]}
    for ds in ("lme_s", "locomo"):
        prs = [(f"{x}-{ds}-seed0-warm", f"{y}-{ds}-seed0-warm") for x, y in pairs] + extra.get(ds, [])
        for ra, rb in prs:
            A, Bq = per_q(runs, ra), per_q(runs, rb)
            ba = {b["question_id"]: set(b["note_ids"]) for b in jl(runs / ra / "bundles.jsonl")}
            bb = {b["question_id"]: set(b["note_ids"]) for b in jl(runs / rb / "bundles.jsonl")}
            same = [q for q in A if q in Bq and A[q].get("sess_all_bundle") == 1.0 and Bq[q].get("sess_all_bundle") == 1.0]
            if not same:
                continue
            flips = np.array([float(A[q]["correct"] != Bq[q]["correct"]) for q in same])
            lo, hi = ci(flips, rng)
            near = [q for q in same if q in ba and q in bb and len(ba[q] & bb[q]) / max(len(ba[q] | bb[q]), 1) >= 0.8]
            nf = np.mean([float(A[q]["correct"] != Bq[q]["correct"]) for q in near]) if near else float("nan")
            name = lambda r: r.replace(f"-{ds}-seed0-warm", "").replace(f"_{ds}_qwen", "")  # noqa: E731
            L.append(f"| {ds} | {name(ra)} vs {name(rb)} | {len(same)} | {flips.mean() * 100:.1f}% [{lo * 100:.1f}, {hi * 100:.1f}] | "
                     f"{len(near)} | {nf * 100:.1f}% |")

    L += ["", "## Is there still a best plan?", "",
          "Test split, the four strong plans. Reader-free first (turn recall@20, session recall@20), then accuracy; "
          "Δ accuracy is paired against dense.", "",
          "| dataset | plan | turn recall@20 | session recall@20 | accuracy | Δ accuracy vs dense [95% CI] |", "|---|---|---|---|---|---|"]
    for ds in ("lme_s", "locomo", "hay_kall"):
        D = per_q(runs, f"dense-{ds}-seed0-warm") if ds != "hay_kall" else {
            r["question_id"]: r for r in json.loads((runs / "dense-hay_kall-seed0-warm" / "metrics.json").read_text())["per_question"] if "correct" in r}
        for p in ("dense", "hybrid", "bounded", "one_hop", "bm25"):
            R = per_q(runs, f"{p}-{ds}-seed0-warm") if ds != "hay_kall" else (
                {r["question_id"]: r for r in json.loads((runs / f"{p}-hay_kall-seed0-warm" / "metrics.json").read_text())["per_question"] if "correct" in r}
                if (runs / f"{p}-hay_kall-seed0-warm" / "metrics.json").exists() else {})
            if not R:
                continue
            t20 = np.mean([r["turn_recall@20"] for r in R.values() if r.get("turn_recall@20") is not None])
            s20 = np.mean([r["sess_recall@20"] for r in R.values() if r.get("sess_recall@20") is not None])
            acc = np.mean([float(r["correct"]) for r in R.values()])
            ids = [q for q in R if q in D]
            d = np.array([float(R[q]["correct"]) - float(D[q]["correct"]) for q in ids])
            lo, hi = ci(d, rng)
            dd = "" if p == "dense" else f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"
            label = {"hay_kall": "LongMemEval_M (100 q, all)"}.get(ds, ds)
            L.append(f"| {label} | {p} | {t20:.3f} | {s20:.3f} | {acc * 100:.1f} | {dd} |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
