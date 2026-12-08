"""N6b: an adaptive evidence budget from answers we already have. Read the small head-selected bundle first; only if
the reader says the information is not available, read the full dense bundle. Accuracy and evidence tokens are
counted per question (a fallback pays for both reads). Paired bootstrap vs always-dense, test split.

  python novel_cascade.py --runs runs --data data --ds lme_s locomo --m 3 5 10 --out results/novel/cascade.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

NA = re.compile(r"not (available|mentioned|provided|specified|stated)|no (information|mention|record)|"
                r"cannot (be )?determine|can't (be )?determine|does not (say|mention|contain)|unknown", re.I)


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ds", nargs="+", default=["lme_s", "locomo"])
    ap.add_argument("--m", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--full", default="dense-{ds}-seed0-warm")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, data = Path(a.runs), Path(a.data)
    L = ["# Adaptive evidence budget: small head-selected bundle first, full bundle only on \"not available\"", "",
         "Test split. Tokens are evidence tokens read per question (a fallback reads both bundles).", "",
         "| dataset | small bundle | fallback rate | accuracy | Δ vs dense [95% CI] | small only | tokens (dense) |",
         "|---|---|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for ds in a.ds:
        split = {q["question_id"]: q.get("split") for q in jl(data / ds / "questions.jsonl")}
        full = runs / a.full.format(ds=ds)
        fa = {r["question_id"]: r for r in jl(full / "answers.jsonl")}
        fb = {r["question_id"]: r["total_tokens"] for r in jl(full / "bundles.jsonl")}
        for m in a.m:
            sm = runs / f"shrinkhead{m}-{ds}"
            sa = {r["question_id"]: r for r in jl(sm / "answers.jsonl")}
            sb = {r["question_id"]: r["total_tokens"] for r in jl(sm / "bundles.jsonl")}
            ids = [q for q in sa if q in fa and split.get(q) == "test" and sa[q].get("judge") and fa[q].get("judge")]
            if not ids:
                continue
            casc, base, small, toks, ftoks, fell = [], [], [], [], [], 0
            for q in ids:
                na = bool(NA.search(sa[q].get("answer") or ""))
                fell += na
                c = fa[q]["judge"]["correct"] if na else sa[q]["judge"]["correct"]
                casc.append(float(c))
                base.append(float(fa[q]["judge"]["correct"]))
                small.append(float(sa[q]["judge"]["correct"]))
                toks.append(sb[q] + (fb[q] if na else 0))
                ftoks.append(fb[q])
            d = np.array(casc) - np.array(base)
            bs = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
            L.append(f"| {ds} | top {m} by heads | {fell / len(ids):.1%} | {np.mean(casc) * 100:.1f} | "
                     f"{d.mean() * 100:+.1f} [{np.percentile(bs, 2.5) * 100:+.1f}, {np.percentile(bs, 97.5) * 100:+.1f}] | "
                     f"{np.mean(small) * 100:.1f} | {np.mean(toks):.0f} ({np.mean(ftoks):.0f}) |")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
