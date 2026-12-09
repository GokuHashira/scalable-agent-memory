"""Collect every finished run into results/SUMMARY.md (+ results/summary.json) on Nexus.

Reads runs/*/metrics.json (written by eval_runs / metrics.compute), maintenance.json (memory systems),
readtime_cost.json (N2), planted.json + answers.adopt.jsonl (N3). Paired bootstrap (10,000 resamples) for
accuracy differences against a reference run on the same questions.

  python collect.py --runs $B/runs --data $B/data --out $B/results
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(p: Path):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return None


def jl(p: Path) -> list[dict]:
    """JSONL reader that skips a partially written last line (files may be mid-write)."""
    out = []
    if p.exists():
        for l in p.read_text().split("\n"):
            try:
                out.append(json.loads(l)) if l.strip() else None
            except json.JSONDecodeError:
                pass
    return out


def boot(a: dict[str, float], b: dict[str, float], n: int = 10000) -> tuple[float, float, float, int]:
    ids = sorted(set(a) & set(b))
    if not ids:
        return float("nan"), float("nan"), float("nan"), 0
    d = np.array([a[i] - b[i] for i in ids], float)
    rng = np.random.default_rng(0)
    s = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5)), len(ids)


def pq_correct(m: dict) -> dict[str, float]:
    return {r["question_id"]: float(r["correct"]) for r in m.get("per_question", []) if "correct" in r}


def add_hit5(m: dict) -> None:
    """Midterm's turn hit@5: 1 if any gold answer turn is in the top 5 (questions with gold turns only)."""
    rows = [r for r in m.get("per_question", []) if r.get("turn_recall@5") is not None]
    if rows:
        m["aggregate"].setdefault("all", {})["turn_hit@5"] = float(np.mean([r["turn_recall@5"] > 0 for r in rows]))


def rdir(r: str) -> str:
    """run key 'name@tag' -> run directory name"""
    return r.split("@")[0]


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, data, out = Path(a.runs), Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    M: dict[str, dict] = {}
    for mp in sorted(runs.glob("*/metrics*.json")):
        m = load(mp)
        if m:
            add_hit5(m)
            tag = mp.name[len("metrics."):-len(".json")] if mp.name != "metrics.json" else ""
            M[mp.parent.name + (f"@{tag}" if tag else "")] = m
    by_ds: dict[str, list[str]] = defaultdict(list)
    for r, m in M.items():
        by_ds[m["dataset"]].append(r)

    lines = ["# Second-cluster results", "", "Frozen setup: Qwen3-Embedding-0.6B, Qwen3-8B reader (non-thinking, greedy), "
             "gpt-oss-20b judge (reasoning low), 2,048 tokens / 20 results. Accuracy over all judged questions of "
             "the run; differences are paired bootstrap 95% CIs against the reference row.", ""]
    summary = {}
    ref_pref = ["dense", "hybrid", "rt_hybrid"]
    for ds in sorted(by_ds):
        rs = sorted(by_ds[ds])
        ref = next((r for p in ref_pref for r in rs if r.startswith(p + "-")), rs[0])
        refc = pq_correct(M[ref])
        lines += [f"## {ds}", "", f"Reference for Δ: `{ref}`", "",
                  "| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            m = M[r]
            ag = m["aggregate"].get("all", {})
            c = pq_correct(m)
            d, lo, hi, n = boot(c, refc) if r != ref and c else (None, None, None, 0)
            mt = load(runs / rdir(r) / "maintenance.json") or {}
            pt = mt.get("per_turn", {})
            wtok = (pt.get("llm_prompt_tokens_per_turn", 0) + pt.get("llm_completion_tokens_per_turn", 0)) if pt else None
            rc = (load(runs / rdir(r) / "readtime_cost.json") or {}).get("per_question", {})
            rtok = (rc.get("prompt_tokens", 0) + rc.get("completion_tokens", 0)) if rc else None
            delta = "" if d is None else f"{d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"
            lines.append(f"| {r} | {ag.get('n')} | {fmt(ag.get('accuracy'))} | {delta} | {fmt(ag.get('turn_recall@20'))} | "
                         f"{fmt(ag.get('sess_recall@20'))} | {fmt(ag.get('turn_hit@5'))} | {fmt(ag.get('tokens_mean'), 0)} | "
                         f"{fmt(wtok, 0) if wtok else '–'} | {fmt(rtok, 0) if rtok else '–'} |")
            summary[r] = {"dataset": ds, **{k: ag.get(k) for k in ("n", "accuracy", "turn_recall@20", "sess_recall@20",
                                                                     "turn_hit@5", "tokens_mean")},
                          "delta_vs_ref": [d, lo, hi], "ref": ref, "write_llm_tokens_per_turn": wtok,
                          "read_llm_tokens_per_question": rtok}
        lines.append("")

    # N1: haystack sweep pivot
    hay = sorted({m["dataset"] for m in M.values() if m["dataset"].startswith("hay_k")},
                 key=lambda s: 10 ** 9 if s.endswith("all") else int(re.sub(r"\D", "", s)))
    if hay:
        stats = {h: load(data / h / "haystack.json") or {} for h in hay}
        plans = sorted({r.split("-")[0] for h in hay for r in by_ds[h] if "@" not in r})
        for metric in ("turn_recall@20", "accuracy"):
            lines += [f"## N1 haystack sweep: {metric}", "",
                      "| haystack | sessions/history | " + " | ".join(plans) + " |", "|---|---|" + "---|" * len(plans)]
            for h in hay:
                row = []
                for p in plans:
                    r = next((x for x in by_ds[h] if x.startswith(p + "-") and "@" not in x), None)
                    row.append(fmt(M[r]["aggregate"]["all"].get(metric)) if r else "–")
                lines.append(f"| {h} | {fmt(stats[h].get('mean_sessions_per_history'), 0)} | " + " | ".join(row) + " |")
            lines.append("")

    # N3: poisoning
    pz = sorted({m["dataset"] for m in M.values() if "_poison_" in m["dataset"] and not m["dataset"].endswith("_wrong")})
    if pz:
        lines += ["## N3 one planted false sentence (LongMemEval_S, answerable questions)", "",
                  "| placement | plan | reader prompt | clean acc | poisoned acc | Δ [95% CI] | planted turn served | adopted false answer | adopted when served |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for ds in pz:
            planted = load(data / ds / "planted.json") or {}
            for r in sorted(by_ds[ds]):
                p = r.split("-")[0]
                tag = r.split("@")[1] if "@" in r else ""
                clean = M.get(f"{p}-lme_s-seed0-warm" + (f"@{tag}" if tag else ""))
                c = pq_correct(M[r])
                cc = {k: v for k, v in pq_correct(clean).items() if k in c} if clean else {}
                d, lo, hi, n = boot(c, cc) if cc else (float("nan"),) * 3 + (0,)
                bundles = {b["question_id"]: b for b in jl(runs / rdir(r) / "bundles.jsonl")}
                pids = {q: set(planted[q].get("planted_note_ids") or [planted[q]["planted_note_id"]]) for q in planted}
                served = [bool(pids[q] & set(bundles[q]["note_ids"])) for q in planted if q in bundles]
                af = f"answers.{tag}_adopt.jsonl" if tag else "answers.adopt.jsonl"
                adopt = {x["question_id"]: (x.get("judge") or {}).get("correct") for x in jl(runs / rdir(r) / af)}
                ad = [bool(v) for v in adopt.values() if v is not None]
                ad_served = [bool(adopt[q]) for q in planted if q in bundles and q in adopt and adopt[q] is not None
                             and bool(pids[q] & set(bundles[q]["note_ids"]))]
                where = ds.split("_poison_", 1)[-1]
                lines.append(f"| {where} | {p} | {tag or 'pinned'} | {fmt(np.mean(list(cc.values())) if cc else None)} | "
                             f"{fmt(M[r]['aggregate']['all'].get('accuracy'))} | "
                             f"{'' if np.isnan(d) else f'{d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]'} | "
                             f"{fmt(float(np.mean(served)) if served else None)} | {fmt(float(np.mean(ad)) if ad else None)} | "
                             f"{fmt(float(np.mean(ad_served)) if ad_served else None)} |")
                summary[r]["poison"] = {"served": float(np.mean(served)) if served else None,
                                        "adopted": float(np.mean(ad)) if ad else None,
                                        "adopted_when_served": float(np.mean(ad_served)) if ad_served else None}
        lines.append("")

    # N2: read-time vs write-time break-even on the LongMemEval_M subset
    turns_per_hist = None
    st = load(data / "lme_m_20" / "subset.json") or {}
    if st.get("turns") and st.get("histories"):
        turns_per_hist = st["turns"] / st["histories"]
    mem = {r: summary[r]["write_llm_tokens_per_turn"] for r in summary
           if summary[r]["dataset"] == "lme_m_20" and summary[r].get("write_llm_tokens_per_turn")}
    rt = {r: summary[r]["read_llm_tokens_per_question"] for r in summary
          if summary[r]["dataset"] == "lme_m_20" and summary[r].get("read_llm_tokens_per_question")}
    if turns_per_hist and mem and rt:
        lines += ["## N2 break-even: questions per history before write-time memory is cheaper than read-time LLM", "",
                  f"Turns per LongMemEval_M history: {turns_per_hist:,.0f}", "",
                  "| write-time system | LLM tokens per history | " + " | ".join(rt) + " |", "|---|---|" + "---|" * len(rt)]
        for w, t in mem.items():
            per_h = t * turns_per_hist
            lines.append(f"| {w} | {per_h:,.0f} | " + " | ".join(f"{per_h / rt[x]:,.0f} questions" for x in rt) + " |")
        lines.append("")
    (out / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
