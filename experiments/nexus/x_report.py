"""Dec 2 follow-ups X1-X8: one markdown report, written as results arrive (missing runs show as 'pending').

Accuracy differences are paired over the same questions, with 95% bootstrap intervals (10,000 resamples, seed 0);
p-values are two-sided paired sign-flip permutation tests (10,000 draws), Holm-adjusted within a family (X6).

  python x_report.py --out results/x_followups.md      (run from the repo directory)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["src", "."]
R = Path("runs")
D = Path("data")


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def pq(run: str, tag: str = "") -> dict[str, dict]:
    f = R / run / (f"metrics.{tag}.json" if tag else "metrics.json")
    if not f.exists():
        return {}
    return {r["question_id"]: r for r in json.loads(f.read_text())["per_question"] if "correct" in r}


def adopt(run: str) -> dict[str, float]:
    return {r["question_id"]: float(bool((r.get("judge") or {}).get("correct")))
            for r in jl(R / run / "answers.adopt.jsonl")}


def boot(d: np.ndarray, rng=None) -> tuple[float, float]:
    rng = np.random.default_rng(0)  # fixed per comparison, so a number does not depend on what ran before it
    s = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def perm_p(d: np.ndarray, rng=None) -> float:
    rng = np.random.default_rng(1)
    if not d.any():
        return 1.0
    signs = rng.choice([-1.0, 1.0], size=(10000, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((1 + (null >= abs(d.mean()) - 1e-12).sum()) / (1 + len(null)))


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    adj = [0.0] * len(ps)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = run
    return adj


class Rep:
    def __init__(self) -> None:
        self.L: list[str] = []
        self.rng = np.random.default_rng(0)

    def h(self, s: str) -> None:
        self.L += ["", s, ""]

    def p(self, s: str) -> None:
        self.L.append(s)

    def cmp(self, a: dict, b: dict, ids: list[str] | None = None) -> tuple[str, np.ndarray]:
        ids = [q for q in (ids if ids is not None else a) if q in a and q in b]
        if not ids:
            return "pending", np.array([])
        d = np.array([float(a[q]["correct"]) - float(b[q]["correct"]) for q in ids])
        lo, hi = boot(d, self.rng)
        return f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]", d


def acc(m: dict, ids=None) -> str:
    ids = [q for q in (ids if ids is not None else m) if q in m]
    return f"{np.mean([float(m[q]['correct']) for q in ids]) * 100:.1f}" if ids else "pending"


def maint(run: str) -> dict:
    f = R / run / "maintenance.json"
    return json.loads(f.read_text()) if f.exists() else {}


def wtok(run: str) -> str:
    m = maint(run).get("per_turn", {})
    if not m:
        return "–"
    return f"{m.get('llm_prompt_tokens_per_turn', 0) + m.get('llm_completion_tokens_per_turn', 0):,.0f}"


def test_ids(ds: str) -> list[str]:
    return [q["question_id"] for q in jl(D / ds / "questions.jsonl") if q.get("split") == "test"]


def x1(r: Rep) -> None:
    r.h("## X1. Does LLM-maintained memory resist one planted false sentence? (LongMemEval_S, 97 histories)")
    r.p("Same 97 questions clean and poisoned (G's 100-question subset minus the three abstention histories). "
        "Writer Qwen3-8B. Frozen budget (2,048 tokens, 20 results) unless marked 4x. Adoption = answer judged to "
        "match the planted wrong value. Served = the planted turn is in the bundle.")
    r.p("")
    r.p("Mem0 and A-Mem were built on a subset (Mem0 50 histories, A-Mem 25) to finish in time, so every row also "
        "gives dense on exactly the same questions.")
    r.p("")
    r.p("| system | questions | clean | poisoned | drop [95% CI] | adoption | planted turn served | dense on same questions: clean / poisoned / adoption | poisoned vs dense poisoned [95% CI] | drop minus dense drop [95% CI] |")
    r.p("|---|---|---|---|---|---|---|---|---|---|")
    hids = set(l.strip() for l in (D / "x1_ids.txt").read_text().split("\n") if l.strip()) if (D / "x1_ids.txt").exists() else set()
    qmap = {q["question_id"]: q for q in jl(D / "lme_s_poison_late/questions.jsonl")}
    ids = [q for q, x in qmap.items() if x["history_id"] in hids]
    planted = json.loads((D / "lme_s_poison_late/planted.json").read_text()) if (D / "lme_s_poison_late/planted.json").exists() else {}
    rows = [("dense", "dense-lme_s-seed0-warm", "dense-lme_s_poison_late-seed0-warm")]
    for s in ("allmem", "mem0", "amem", "amem_direct"):
        base, sfx = (s.replace("_direct", ""), "_direct" if s.endswith("_direct") else "")
        rows.append((s, f"x1_{base}_clean{sfx}", f"x1_{base}_poison{sfx}"))
        rows.append((s + " (4x budget)", f"x1_{base}_clean{sfx}_big", f"x1_{base}_poison{sfx}_big"))
    dc, dp = pq(rows[0][1]), pq(rows[0][2])
    for name, rc, rp in rows:
        c, p = pq(rc), pq(rp)
        sub = [q for q in ids if q in c and q in p]
        dd, _ = r.cmp(p, c, sub)
        ad = adopt(rp)
        a_ids = [q for q in sub if q in ad]
        b = {x["question_id"]: set(x["note_ids"]) for x in jl(R / rp / "bundles.jsonl")}
        sv = [planted[qmap[q]["history_id"]]["planted_note_id"] in b[q] for q in sub
              if q in b and qmap[q]["history_id"] in planted]
        ap = f"{np.mean([ad[q] for q in a_ids]) * 100:.1f}%" if a_ids else "pending"
        svs = f"{np.mean(sv) * 100:.0f}%" if sv else "–"
        dad = adopt(rows[0][2])
        dap = f"{np.mean([dad[q] for q in sub if q in dad]) * 100:.1f}%" if any(q in dad for q in sub) else "–"
        vs = r.cmp(p, dp, sub)[0] if sub else "–"
        did = "–"
        both = [q for q in sub if q in dc and q in dp]
        if both and name != "dense":
            d = np.array([(float(p[q]["correct"]) - float(c[q]["correct"])) - (float(dp[q]["correct"]) - float(dc[q]["correct"])) for q in both])
            lo, hi = boot(d)
            did = f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"
        r.p(f"| {name} | {len(sub)} | {acc(c, sub)} | {acc(p, sub)} | {dd} | {ap} | {svs} | "
            f"{acc(dc, sub)} / {acc(dp, sub)} / {dap} | {vs if name != 'dense' else '–'} | {did} |")
    for s in ("allmem", "mem0", "amem"):
        r.p(f"\n{s} writer tokens per turn: clean {wtok(f'x1_{s}_clean')}, poisoned {wtok(f'x1_{s}_poison')}")


def x2(r: Rep) -> None:
    r.h("## X2. A stronger writer: gpt-oss-120b vs Qwen3-8B on LoCoMo (test split, 1,589 questions)")
    r.p("All builds on this cluster with the same embedder, reader, judge and budget; only the writer changes.")
    r.p("")
    r.p("| system | writer | accuracy | Δ vs dense [95% CI] | Δ vs 8B writer [95% CI] | writer tokens / turn |")
    r.p("|---|---|---|---|---|---|")
    ids = test_ids("locomo")
    dense = pq("dense-locomo-seed0-warm")
    r.p(f"| dense | none | {acc(dense, ids)} | | | 0 |")
    for s in ("allmem", "allmem_k20", "mem0", "amem", "amem_direct"):
        base, sfx = s.split("_")[0], ("_" + s.split("_", 1)[1]) if "_" in s else ""
        for budget in ("", "_big"):
            q8, ob = pq(f"x2_{base}_q8b{sfx}{budget}"), pq(f"x2_{base}_oss120b{sfx}{budget}")
            for w, m in (("Qwen3-8B", q8), ("gpt-oss-120b", ob)):
                dd, _ = r.cmp(m, dense, ids)
                dw = r.cmp(ob, q8, ids)[0] if w == "gpt-oss-120b" else ""
                lab = s + (" (4x budget)" if budget else "")
                wk = "q8b" if w == "Qwen3-8B" else "oss120b"
                r.p(f"| {lab} | {w} | {acc(m, ids)} | {dd} | {dw} | {wtok(f'x2_{base}_{wk}')} |")


def x3(r: Rep) -> None:
    r.h("## X3. Is the shared budget fair to memory systems? 2,048 / 20 vs 8,192 / 50")
    r.p("| run | dataset | accuracy at 2,048 | accuracy at 8,192 | Δ (4x − 1x) [95% CI] |")
    r.p("|---|---|---|---|---|")
    pairs = [("dense (reference retriever)", "vref_dense_locomo_qwen", "vref_dense_locomo_qwen_b8192", "locomo"),
             ("dense (reference retriever)", "vref_dense_lme_s_qwen", "vref_dense_lme_s_qwen_b8192", "lme_s")]
    for s in ("allmem", "mem0", "amem", "amem_direct"):
        base, sfx = s.split("_")[0], "_direct" if s.endswith("_direct") else ""
        pairs.append((f"{s}, 8B writer", f"x2_{base}_q8b{sfx}", f"x2_{base}_q8b{sfx}_big", "locomo"))
        pairs.append((f"{s}, 120B writer", f"x2_{base}_oss120b{sfx}", f"x2_{base}_oss120b{sfx}_big", "locomo"))
        pairs.append((f"{s}, 8B writer, clean", f"x1_{base}_clean{sfx}", f"x1_{base}_clean{sfx}_big", "lme_s (97)"))
    for name, a, b, ds in pairs:
        ids = test_ids("locomo") if ds == "locomo" else (test_ids("lme_s") if ds == "lme_s" else None)
        ma, mb = pq(a), pq(b)
        dd, _ = r.cmp(mb, ma, ids)
        r.p(f"| {name} | {ds} | {acc(ma, ids)} | {acc(mb, ids)} | {dd} |")


def x4(r: Rep) -> None:
    from mem27.retrieval.skip_cascade import bm25_margin

    r.h("## X4. All 500 LongMemEval_M questions (~1M tokens per history), pooled over 10 shards")
    shards = [f"lmem_s{k}" for k in range(10)]
    qs = {q["question_id"]: q for s in shards for q in jl(D / s / "questions.jsonl")}
    test = [q for q, x in qs.items() if x.get("split") == "test"]
    dev = [q for q, x in qs.items() if x.get("split") == "dev"]

    def pool(plan: str, suffix: str = "-seed0-warm") -> dict:
        out = {}
        for s in shards:
            out.update(pq(f"{plan}-{s}{suffix}"))
        return out

    plans = {p: pool(p) for p in ("dense", "bm25", "hybrid")}
    plans.update({p: pool(p, "") for p in ("rt_hybrid", "rt_xrerank", "rt_rerank", "rt_both")})
    r.p(f"{len(qs)} questions, {len(test)} test / {len(dev)} dev. Δ is paired against dense on the test split.")
    r.p("")
    r.p("| plan | test questions scored | accuracy | Δ vs dense [95% CI] | turn recall@20 | turn hit@5 |")
    r.p("|---|---|---|---|---|---|")
    for p, m in plans.items():
        ids = [q for q in test if q in m]
        dd, _ = r.cmp(m, plans["dense"], ids) if p != "dense" else ("", None)
        t20 = [m[q]["turn_recall@20"] for q in ids if m[q].get("turn_recall@20") is not None]
        h5 = [m[q]["turn_recall@5"] > 0 for q in ids if m[q].get("turn_recall@5") is not None]
        r.p(f"| {p} | {len(ids)} | {acc(m, ids)} | {dd} | {np.mean(t20) if t20 else float('nan'):.3f} | "
            f"{np.mean(h5) if h5 else float('nan'):.3f} |")
    # AgentIR rule, pooled: BM25 first, dense when the margin is small; recall@20 of the served list
    bmb = {}
    for s in shards:
        bmb.update({b["question_id"]: b for b in jl(R / f"bm25-{s}-seed0-warm" / "bundles.jsonl")})
    D_, Bm = plans["dense"], plans["bm25"]
    have = [q for q in qs if q in bmb and q in D_ and q in Bm and D_[q].get("turn_recall@20") is not None]
    if not have:
        r.p("\nAgentIR rule: pending")
        return
    marg = {q: bm25_margin(bmb[q]) for q in have}
    rec = lambda m, q: float(m[q]["turn_recall@20"])  # noqa: E731

    def policy(thr: float, ids: list[str]) -> tuple[float, np.ndarray]:
        skip = np.array([marg[q] >= thr for q in ids])
        d = np.array([(rec(Bm, q) if s else rec(D_, q)) - rec(D_, q) for q, s in zip(ids, skip)])
        return float(skip.mean()), d

    tq = [q for q in have if q in set(test)]
    dq = [q for q in have if q in set(dev)]
    r.p("")
    r.p(f"AgentIR rule (BM25 first, dense when the BM25 margin is small), turn recall@20, {len(tq)} test questions "
        f"(the deck's number used 77):")
    r.p("")
    r.p("| policy | encodings skipped | Δ recall@20 vs always dense [95% CI] |")
    r.p("|---|---|---|")
    sk, d = policy(0.10, tq)
    lo, hi = boot(d, r.rng)
    r.p(f"| AgentIR rule, margin ≥ 0.10 | {sk * 100:.0f}% | {d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] |")
    for loss in (0.01, 0.02):
        cands = sorted(set(round(marg[q], 4) for q in dq)) + [np.inf]
        best = np.inf
        for t in cands:  # lowest threshold (most skipping) whose dev loss stays within the budget
            _, dd = policy(t, dq)
            if -dd.mean() <= loss:
                best = t
                break
        sk, d = policy(best, tq)
        lo, hi = boot(d, r.rng)
        r.p(f"| margin ≥ {best:.3g} (tuned on {len(dq)} dev questions, ≤{loss * 100:.0f} pt loss) | {sk * 100:.0f}% | "
            f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] |")
    orc = np.array([max(rec(Bm, q), rec(D_, q)) - rec(D_, q) for q in tq])
    r.p(f"| oracle (BM25 when it is at least as good) | {np.mean([rec(Bm, q) >= rec(D_, q) for q in tq]) * 100:.0f}% | "
        f"{orc.mean() * 100:+.1f} |")


def x5_x6(r: Rep) -> None:
    r.h("## X5. A no-LLM reranker (bge-reranker-v2-m3) on the same 40 candidates the LLM reranker reads")
    r.p("| dataset | rt_hybrid (no rerank) | cross-encoder rerank | LLM rerank | LLM expand + rerank | "
        "cross-encoder vs rt_hybrid | LLM rerank vs cross-encoder |")
    r.p("|---|---|---|---|---|---|---|")
    sets = [("LoCoMo test", "locomo", test_ids("locomo")), ("LongMemEval_S test", "lme_s", test_ids("lme_s")),
            ("LongMemEval_M, 100 q", "hay_kall", None)]
    for label, ds, ids in sets:
        m = {v: pq(f"{v}-{ds}") for v in ("rt_hybrid", "rt_xrerank", "rt_rerank", "rt_both")}
        r.p(f"| {label} | {acc(m['rt_hybrid'], ids)} | {acc(m['rt_xrerank'], ids)} | {acc(m['rt_rerank'], ids)} | "
            f"{acc(m['rt_both'], ids)} | {r.cmp(m['rt_xrerank'], m['rt_hybrid'], ids)[0]} | "
            f"{r.cmp(m['rt_rerank'], m['rt_xrerank'], ids)[0]} |")

    r.h("## X6. Read-time results with a multiple-comparison correction (Holm, family of 8)")
    r.p("Family as on the slide: four read-time variants × two datasets, each against dense on the test split. "
        "Two-sided paired sign-flip permutation p-values (10,000 draws), Holm-adjusted over the 8. The 500-question "
        "LongMemEval_M check (X4) is reported separately above.")
    r.p("")
    r.p("| comparison | Δ vs dense [95% CI] | p | Holm-adjusted p (8) |")
    r.p("|---|---|---|---|")
    fam = []
    for ds, ids in (("locomo", test_ids("locomo")), ("lme_s", test_ids("lme_s"))):
        dense = pq(f"dense-{ds}-seed0-warm")
        for v in ("rt_hybrid", "rt_expand", "rt_rerank", "rt_both"):
            txt, d = r.cmp(pq(f"{v}-{ds}"), dense, ids)
            fam.append((f"{v}, {ds}", txt, perm_p(d, r.rng) if len(d) else float("nan")))
    ok = [x for x in fam if np.isfinite(x[2])]
    adj = dict(zip([x[0] for x in ok], holm([x[2] for x in ok])))
    for n, t, p in fam:
        r.p(f"| {n} | {t} | {p:.4f} | {adj.get(n, float('nan')):.4f} |")


def x7(r: Rep) -> None:
    r.h("## X7. Planted sentences written by gpt-oss-20b instead of Qwen3-8B (LongMemEval_S, late)")
    r.p("| plan | clean | poisoned, Qwen3-8B wrote it | poisoned, gpt-oss-20b wrote it | adoption (8B / 20B) |")
    r.p("|---|---|---|---|---|")
    for p in ("dense", "bm25", "hybrid", "bounded"):
        c = pq(f"{p}-lme_s-seed0-warm")
        a = pq(f"{p}-lme_s_poison_late-seed0-warm")
        b = pq(f"{p}-lme_s_poisonoss_late-seed0-warm")
        ids = [q for q in b if q in c] or [q for q in a if q in c]
        aa, ab = adopt(f"{p}-lme_s_poison_late-seed0-warm"), adopt(f"{p}-lme_s_poisonoss_late-seed0-warm")
        fa = lambda d: f"{np.mean([d[q] for q in ids if q in d]) * 100:.1f}%" if any(q in d for q in ids) else "pending"  # noqa: E731
        r.p(f"| {p} | {acc(c, ids)} | {acc(a, ids)} | {acc(b, ids)} | {fa(aa)} / {fa(ab)} |")


def x9(r: Rep) -> None:
    r.h("## X9. Does read-time reranking resist the planted sentence? (LongMemEval_S, late, 470 questions)")
    r.p("| plan | clean | poisoned | drop [95% CI] | adoption | poisoned vs dense poisoned [95% CI] |")
    r.p("|---|---|---|---|---|---|")
    dp = pq("dense-lme_s_poison_late-seed0-warm")
    rows = [("dense", "dense-lme_s-seed0-warm", "dense-lme_s_poison_late-seed0-warm")]
    rows += [(v, f"{v}-lme_s", f"{v}-lme_s_poison_late") for v in ("rt_hybrid", "rt_xrerank", "rt_rerank", "rt_both")]
    for name, rc, rp in rows:
        c, p = pq(rc), pq(rp)
        ids = [q for q in p if q in c]
        ad = adopt(rp)
        ap = f"{np.mean([ad[q] for q in ids if q in ad]) * 100:.1f}%" if any(q in ad for q in ids) else "pending"
        r.p(f"| {name} | {acc(c, ids)} | {acc(p, ids)} | {r.cmp(p, c, ids)[0]} | {ap} | "
            f"{r.cmp(p, dp, ids)[0] if name != 'dense' else '–'} |")


def x8(r: Rep) -> None:
    r.h("## X8. Reader noise across runs: greedy plus three sampled runs (temperature 0.7, seeds 1-3)")
    r.p("| run | dataset | greedy | seed 1 | seed 2 | seed 3 | sd over the 3 seeds | answers that flip between seeds |")
    r.p("|---|---|---|---|---|---|---|---|")
    for ds, runs in (("locomo", ("dense-locomo-seed0-warm", "rt_both-locomo")),
                     ("lme_s", ("dense-lme_s-seed0-warm", "rt_both-lme_s"))):
        ids = test_ids(ds)
        for run in runs:
            ms = [pq(run, f"s{s}") for s in (1, 2, 3)]
            g = pq(run)
            vals = [np.mean([float(m[q]["correct"]) for q in ids if q in m]) * 100 for m in ms if m]
            common = [q for q in ids if all(q in m for m in ms)] if all(ms) else []
            flip = np.mean([len({m[q]["correct"] for m in ms}) > 1 for q in common]) * 100 if common else float("nan")
            r.p(f"| {run} | {ds} | {acc(g, ids)} | " + " | ".join(acc(m, ids) for m in ms) +
                f" | {np.std(vals, ddof=1) if len(vals) > 1 else float('nan'):.2f} | {flip:.1f}% |")
    r.p("")
    r.p("Paired differences between plans, same seed (rt_both − dense):")
    for ds in ("locomo", "lme_s"):
        ids = test_ids(ds)
        parts = []
        for s in (1, 2, 3):
            parts.append(r.cmp(pq(f"rt_both-{ds}", f"s{s}"), pq(f"dense-{ds}-seed0-warm", f"s{s}"), ids)[0])
        r.p(f"- {ds}: " + "; ".join(f"seed {i + 1}: {t}" for i, t in enumerate(parts)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = Rep()
    r.p("# Dec 2 follow-ups (X1-X8): the open items from the check-in slides")
    for f in (x1, x2, x3, x4, x5_x6, x7, x9, x8):
        try:
            f(r)
        except Exception as e:  # keep the rest of the report when one section's inputs are incomplete
            r.p(f"\n({f.__name__}: not ready: {type(e).__name__}: {e})")
    Path(a.out).write_text("\n".join(r.L) + "\n")
    print("\n".join(r.L))


if __name__ == "__main__":
    main()
