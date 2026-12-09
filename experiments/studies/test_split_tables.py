"""Test-split versions of the tables that will be quoted (dev was used for tuning elsewhere in the project).

Reads per-question rows from runs/*/metrics*.json and keeps split == "test" (LongMemEval_S: 400, LoCoMo: 1,589).
Every Δ is a paired bootstrap 95% CI (10,000 resamples, seed 0) against the reference run on the same questions.

  python test_split_tables.py --runs runs --out results/test_split.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def rows(runs: Path, run: str) -> dict[str, dict]:
    name, _, tag = run.partition("@")
    f = runs / name / (f"metrics.{tag}.json" if tag else "metrics.json")
    if not f.exists():
        return {}
    m = json.loads(f.read_text())
    return {r["question_id"]: r for r in m["per_question"] if r.get("split") == "test" and "correct" in r}


def boot(a: dict, b: dict) -> tuple[float, float, float, int]:
    ids = sorted(set(a) & set(b))
    d = np.array([float(a[i]["correct"]) - float(b[i]["correct"]) for i in ids])
    s = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)
    return d.mean() * 100, np.percentile(s, 2.5) * 100, np.percentile(s, 97.5) * 100, len(ids)


def hit5(r: dict) -> float | None:
    vals = [x["turn_recall@5"] > 0 for x in r.values() if x.get("turn_recall@5") is not None]
    return float(np.mean(vals)) if vals else None


def rec(r: dict, k: str) -> float | None:
    vals = [x[k] for x in r.values() if x.get(k) is not None]
    return float(np.mean(vals)) if vals else None


def table(runs: Path, title: str, ref: str, names: list[str], label=lambda s: s) -> list[str]:
    R = rows(runs, ref)
    out = [f"### {title}", "", f"Reference: `{ref}` (test split, n = {len(R)})", "",
           "| run | n | accuracy | Δ vs ref [95% CI] | turn recall@20 | turn hit@5 |", "|---|---|---|---|---|---|"]
    for n in names:
        r = rows(runs, n)
        if not r:
            out.append(f"| {label(n)} | – | missing | | | |")
            continue
        acc = np.mean([float(x["correct"]) for x in r.values()]) * 100
        if n == ref:
            d = ""
        else:
            dd, lo, hi, _ = boot(r, R)
            d = f"{dd:+.1f} [{lo:+.1f}, {hi:+.1f}]"
        t20, h5 = rec(r, "turn_recall@20"), hit5(r)
        out.append(f"| {label(n)} | {len(r)} | {acc:.1f} | {d} | {t20:.3f} | {h5:.3f} |" if t20 is not None and h5 is not None
                   else f"| {label(n)} | {len(r)} | {acc:.1f} | {d} | – | – |")
    return out + [""]


def poison(runs: Path) -> list[str]:
    out = ["### N3 poisoning (test split, answerable questions)", "",
           "| placement | plan | prompt | clean | poisoned | Δ poisoned − clean [95% CI] | n |", "|---|---|---|---|---|---|---|"]
    for w in ("late", "early", "late_x3", "late_asst"):
        for p in ("dense", "hybrid", "bounded", "one_hop", "summary_first", "bm25"):
            for tag in ("", "skeptic"):
                pr = rows(runs, f"{p}-lme_s_poison_{w}-seed0-warm" + (f"@{tag}" if tag else ""))
                cl = rows(runs, f"{p}-lme_s-seed0-warm" + (f"@{tag}" if tag else ""))
                if not pr or not cl:
                    continue
                cl = {k: v for k, v in cl.items() if k in pr}
                d, lo, hi, n = boot(pr, cl)
                out.append(f"| {w} | {p} | {tag or 'pinned'} | {np.mean([float(x['correct']) for x in cl.values()])*100:.1f} | "
                           f"{np.mean([float(x['correct']) for x in pr.values()])*100:.1f} | {d:+.1f} [{lo:+.1f}, {hi:+.1f}] | {n} |")
    return out + [""]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    plans = ["dense", "bm25", "hybrid", "bounded", "one_hop", "summary_first"]
    L = ["# Test-split tables (dev excluded)", "",
         "Same runs as SUMMARY.md, restricted to the test split: LongMemEval_S 400 questions (376 with gold turns "
         "for the recall columns), LoCoMo 1,589. Paired bootstrap 95% CIs, 10,000 resamples, seed 0.", ""]
    L += table(runs, "Six plans, LongMemEval_S", "dense-lme_s-seed0-warm", [f"{p}-lme_s-seed0-warm" for p in plans])
    L += table(runs, "Six plans, LoCoMo", "dense-locomo-seed0-warm", [f"{p}-locomo-seed0-warm" for p in plans])
    L += table(runs, "Harness-validation reference retrievers (vref) on Qwen3 (LongMemEval_S)", "dense-lme_s-seed0-warm",
               ["dense-lme_s-seed0-warm", "vref_bm25_lme_s_qwen", "vref_dense_lme_s_qwen", "vref_hybrid_lme_s_qwen"]
               + [f"vref_hybrid_lme_s_qwen_b{c}" for c in (256, 512, 1024, 4096, 8192)])
    for ds in ("locomo", "lme_s"):
        rt = ["rt_hybrid", "rt_expand", "rt_rerank", "rt_both", "rt_rerank_d10", "rt_rerank_d20", "rt_rerank_d80", "attnhead"]
        L += table(runs, f"N2 read-time LLM and N4 attention heads, {ds}", f"dense-{ds}-seed0-warm",
                   [f"dense-{ds}-seed0-warm"] + [f"{v}-{ds}" for v in rt])
    for p in ("dense", "hybrid", "bounded", "bm25"):
        L += table(runs, f"Defense prompt on clean LongMemEval_S, {p} (Δ vs the pinned prompt)", f"{p}-lme_s-seed0-warm",
                   [f"{p}-lme_s-seed0-warm", f"{p}-lme_s-seed0-warm@skeptic"])
    L += poison(runs)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
