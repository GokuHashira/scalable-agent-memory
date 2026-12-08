"""N1b: why does a bigger memory hurt? Split the accuracy lost between haystack sizes into
  coverage    the bundle no longer contains every gold session (retrieval missed something), and
  distraction the bundle still contains every gold session, but the reader gets it wrong more often.

accuracy = p * a1 + (1 - p) * a0, with p = share of questions whose bundle holds all gold sessions,
a1 = accuracy when it does, a0 = accuracy when it does not. Between the smallest haystack and size k the change is
split symmetrically (average of the two one-at-a-time orders):
  coverage    = (p_k - p_0) * mean(a1 - a0 over the two sizes)
  distraction = mean(p) * (a1_k - a1_0)
  residual    = mean(1 - p) * (a0_k - a0_0)
Bootstrap CIs over questions (paired: the same questions at every size).

  python novel_distraction.py --runs runs --plans dense hybrid bm25 bounded --out results/novel/distraction.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def per_q(m: dict) -> dict[str, tuple[float, float]]:
    return {r["question_id"]: (float(r["correct"]), float(r.get("sess_all_bundle") or 0.0))
            for r in m["per_question"] if "correct" in r and r.get("sess_all_bundle") is not None}


def parts(x0: np.ndarray, g0: np.ndarray, xk: np.ndarray, gk: np.ndarray):
    def stats(x, g):
        p = g.mean()
        a1 = x[g == 1].mean() if (g == 1).any() else 0.0
        a0 = x[g == 0].mean() if (g == 0).any() else 0.0
        return p, a1, a0
    p0, a10, a00 = stats(x0, g0)
    pk, a1k, a0k = stats(xk, gk)
    cov = (pk - p0) * ((a10 - a00) + (a1k - a0k)) / 2
    dis = (p0 + pk) / 2 * (a1k - a10)
    res = (2 - p0 - pk) / 2 * (a0k - a00)
    return xk.mean() - x0.mean(), cov, dis, res, (p0, a10, a00, pk, a1k, a0k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--plans", nargs="+", default=["dense", "hybrid", "bm25", "bounded"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs = Path(a.runs)
    sizes = sorted({re.sub(r"^.*-hay_k(\w+)-seed0-warm$", r"\1", p.parent.name) for p in runs.glob("*-hay_k*-seed0-warm/metrics.json")},
                   key=lambda s: 10 ** 9 if s == "all" else int(s))
    lines = ["# Why a bigger memory hurts: coverage vs distraction (same 100 LongMemEval_M questions)", "",
             "Change in accuracy from the evidence-only haystack (k0) to each size, split into coverage (gold "
             "sessions dropped out of the bundle), distraction (bundle still holds every gold session, reader wrong "
             "more often) and a residual; points, paired bootstrap 95% CI.", "",
             "| plan | haystack | Δ accuracy | coverage | distraction | residual | p(all gold) | acc given all gold |",
             "|---|---|---|---|---|---|---|---|"]
    out = {}
    rng = np.random.default_rng(0)
    for plan in a.plans:
        base = runs / f"{plan}-hay_k0-seed0-warm" / "metrics.json"
        if not base.exists():
            continue
        b = per_q(json.loads(base.read_text()))
        for k in sizes:
            if k == "0":
                continue
            f = runs / f"{plan}-hay_k{k}-seed0-warm" / "metrics.json"
            if not f.exists():
                continue
            m = per_q(json.loads(f.read_text()))
            ids = sorted(set(b) & set(m))
            x0 = np.array([b[i][0] for i in ids]); g0 = np.array([b[i][1] for i in ids])
            xk = np.array([m[i][0] for i in ids]); gk = np.array([m[i][1] for i in ids])
            d, cov, dis, res, st = parts(x0, g0, xk, gk)
            bs = []
            for _ in range(2000):
                j = rng.integers(0, len(ids), len(ids))
                bs.append(parts(x0[j], g0[j], xk[j], gk[j])[:4])
            lo, hi = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
            f2 = lambda v, i: f"{v * 100:+.1f} [{lo[i] * 100:+.1f}, {hi[i] * 100:+.1f}]"  # noqa: E731
            lines.append(f"| {plan} | k{k} | {f2(d, 0)} | {f2(cov, 1)} | {f2(dis, 2)} | {f2(res, 3)} | "
                         f"{st[3]:.2f} | {st[4]:.3f} |")
            out[f"{plan}@k{k}"] = {"delta": d, "coverage": cov, "distraction": dis, "residual": res,
                                   "p_all_gold": st[3], "acc_all_gold": st[4], "n": len(ids)}
    Path(a.out).write_text("\n".join(lines) + "\n")
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
