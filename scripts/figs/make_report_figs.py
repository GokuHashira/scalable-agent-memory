"""Extra report figures (fig6-fig12), drawn from saved run outputs; no model, no GPU.

  PYTHONPATH=src:. python scripts/figs/make_report_figs.py --runs runs --out <dir> --graphiti runs/graphiti-locomo-t1

Reuses the style and helpers of scripts/figs/make_figures.py. Differences against dense are paired bootstrap
intervals (10,000 resamples, seed 0) over the questions both runs answered, the same as docs/final.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.figs.make_figures import (  # noqa: F401  (style is applied on import)
    AQUA, BLUE, GRID, MAGENTA, MUTED, ORANGE, SYSTEM_COLOUR, TEXT, WRITER_MARKER, YELLOW, plt, save,
)

GREY = "#9a9a9a"
WRITERS = ("Qwen3-8B", "gpt-oss-20b", "Qwen3-32B")
MEMSYS = [  # (run, system, writer)
    ("allmem_k20-locomo", "All-Mem", "Qwen3-8B"),
    ("allmem_k20-gptoss20b-locomo", "All-Mem", "gpt-oss-20b"),
    ("allmem_k20-qwen32b-locomo", "All-Mem", "Qwen3-32B"),
    ("mem0-locomo", "Mem0", "Qwen3-8B"),
    ("mem0-gptoss20b-locomo", "Mem0", "gpt-oss-20b"),
    ("mem0-qwen32b-locomo", "Mem0", "Qwen3-32B"),
    ("amem_direct-v2-locomo", "A-Mem", "Qwen3-8B"),
    ("amem_direct-gptoss20b-locomo", "A-Mem", "gpt-oss-20b"),
    ("amem_direct-qwen32b-locomo", "A-Mem", "Qwen3-32B"),
]


def per_question(run: Path, split: str = "test") -> dict[str, dict]:
    rows = json.loads((run / "metrics.json").read_text())["per_question"]
    return {r["question_id"]: r for r in rows if split in (None, r.get("split"))}


def acc(rows: dict[str, dict]) -> float:
    vals = [float(r["correct"]) for r in rows.values() if r.get("correct") is not None]
    return 100 * sum(vals) / len(vals)


def recall(rows: dict[str, dict], key: str = "turn_recall@20") -> float:
    vals = [r[key] for r in rows.values() if r.get(key) is not None and not r.get("abstention")]
    return 100 * sum(vals) / len(vals)


def paired(a: dict, b: dict, key: str = "correct", n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """a minus b in points, with a 95% paired bootstrap interval."""
    ids = sorted(i for i in a if i in b and a[i].get(key) is not None and b[i].get(key) is not None)
    d = np.array([float(a[i][key]) - float(b[i][key]) for i in ids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return 100 * d.mean(), 100 * lo, 100 * hi


def tokens_per_turn(run: Path) -> float:
    p = run / "maintenance.json"
    if not p.exists():
        return 0.0
    t = json.loads(p.read_text())["per_turn"]
    return t.get("llm_prompt_tokens_per_turn", 0.0) + t.get("llm_completion_tokens_per_turn", 0.0)


def memsys_rows(runs: Path, graphiti: Path | None) -> list[tuple[str, str, str]]:
    rows = [r for r in MEMSYS if (runs / r[0] / "metrics.json").exists()]
    if graphiti and (graphiti / "metrics.json").exists():
        rows.append((str(graphiti), "Graphiti", "Qwen3-8B"))
    return rows


def run_path(runs: Path, name: str) -> Path:
    p = Path(name)
    return p if p.is_absolute() or p.exists() else runs / name


# fig6: forest plot of every memory system against dense, LoCoMo
def fig_forest(runs: Path, out: Path, graphiti: Path | None) -> None:
    dense = per_question(runs / "dense-locomo-seed0-warm")
    rows, labels = [], []
    for name, system, writer in memsys_rows(runs, graphiti):
        q = per_question(run_path(runs, name))
        d, lo, hi = paired(q, dense)
        rows.append({"system": system, "writer": writer, "accuracy": round(acc(q), 2), "diff_vs_dense": round(d, 2),
                     "ci_low": round(lo, 2), "ci_high": round(hi, 2), "n": len(q)})
        labels.append(f"{d:+.1f} [{lo:+.1f}, {hi:+.1f}]")  # from unrounded values (no double rounding)
    fig, ax = plt.subplots(figsize=(7.2, 0.46 * len(rows) + 1.6))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        c = SYSTEM_COLOUR[r["system"]]
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, linewidth=2.2, solid_capstyle="round")
        ax.scatter(r["diff_vs_dense"], y, marker=WRITER_MARKER[r["writer"]], s=60, color=c, edgecolor="white",
                   linewidth=1.2, zorder=3)
        ax.text(15.5, y, labels[i], va="center", ha="right", fontsize=10.5, color=MUTED)
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{r['system']} · {r['writer']}" for r in reversed(rows)], fontsize=11.5)
    ax.tick_params(axis="x", labelsize=11)
    ax.set_xlim(-18, 15.8)
    ax.set_xticks([-15, -10, -5, 0, 5])
    ax.set_xlabel("Accuracy difference from dense retrieval, points (95% paired bootstrap interval)", fontsize=11)
    ax.set_title("LoCoMo: no memory system is significantly above dense retrieval", loc="left", fontsize=13)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig6_memsys_forest", rows)


# fig7: accuracy by question type
def fig_per_type(runs: Path, out: Path) -> None:
    series = [("gold_locomo", "Gold evidence", GREY), ("dense-locomo-seed0-warm", "Dense", BLUE),
              ("bm25-locomo-seed0-warm", "BM25", "#8fb9ec"), ("allmem_k20-locomo", "All-Mem (8B)", ORANGE),
              ("mem0-qwen32b-locomo", "Mem0 (32B)", AQUA), ("amem_direct-v2-locomo", "A-Mem direct (8B)", YELLOW)]
    types = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial"]
    rows = []
    for run, label, _ in series:
        q = per_question(runs / run)
        for t in types:
            sub = {k: v for k, v in q.items() if v.get("question_type") == t}
            rows.append({"run": run, "label": label, "type": t, "n": len(sub), "accuracy": round(acc(sub), 2)})
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    w = 0.8 / len(series)
    for j, (run, label, colour) in enumerate(series):
        ys = [next(r["accuracy"] for r in rows if r["run"] == run and r["type"] == t) for t in types]
        xs = [i - 0.4 + w * (j + 0.5) for i in range(len(types))]
        ax.bar(xs, ys, width=w * 0.92, color=colour, label=label)
    ns = {t: next(r["n"] for r in rows if r["type"] == t) for t in types}
    ax.set_xticks(range(len(types)))
    ax.set_xticklabels([f"{t}\n(n={ns[t]})" for t in types])
    ax.set_ylabel("Answer accuracy, %")
    ax.set_ylim(0, 100)
    ax.set_title("LoCoMo test questions: accuracy by question type", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig7_per_type", rows)


# fig8: evidence quality drives accuracy (turn recall@20 against accuracy)
# label heights (accuracy units) for the four retrieval plans inside the crowded top-right cluster
CLUSTER_LABEL_Y = {"one-hop links": 64.0, "dense": 63.0, "bounded": 62.0, "hybrid": 61.1}


def fig_recall_vs_accuracy(runs: Path, out: Path, graphiti: Path | None) -> None:
    pts = [("dense-locomo-seed0-warm", "Retrieval only", "dense", "none"),
           ("hybrid-locomo-seed0-warm", "Retrieval only", "hybrid", "none"),
           ("bm25-locomo-seed0-warm", "Retrieval only", "BM25", "none"),
           ("one_hop-locomo-seed0-warm", "Retrieval only", "one-hop links", "none"),
           ("bounded-locomo-seed0-warm", "Retrieval only", "bounded", "none"),
           ("summary_first-locomo-seed0-warm", "Retrieval only", "summary-first", "none")]
    pts += [(n, s, "", w) for n, s, w in memsys_rows(runs, graphiti)]
    rows = []
    for name, system, label, writer in pts:
        p = run_path(runs, name)
        if not (p / "metrics.json").exists():
            continue
        q = per_question(p)
        rows.append({"run": p.name, "system": system, "label": label, "writer": writer,
                     "turn_recall_at_20": round(recall(q), 2), "accuracy": round(acc(q), 2)})
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for r in rows:
        ax.scatter(r["turn_recall_at_20"], r["accuracy"], s=60, color=SYSTEM_COLOUR[r["system"]],
                   marker=WRITER_MARKER[r["writer"]], edgecolor="white", linewidth=1.2, zorder=3)
        if not r["label"]:
            continue
        xy = (r["turn_recall_at_20"], r["accuracy"])
        if r["label"] in CLUSTER_LABEL_Y:
            # crowded top-right cluster: labels stacked in the empty space to its right, same vertical order as
            # the points, with leader lines drawn under the markers so no label sits on a point
            ax.annotate(r["label"], xy, xytext=(79.0, CLUSTER_LABEL_Y[r["label"]]), textcoords="data",
                        ha="left", va="center", fontsize=9.5, color=MUTED, zorder=2,
                        arrowprops=dict(arrowstyle="-", color=GREY, lw=0.7, shrinkA=2, shrinkB=4, zorder=1))
        elif r["label"] == "BM25":  # above-left, clear of the A-Mem square just below the point
            ax.annotate(r["label"], xy, xytext=(-8, 7), textcoords="offset points", ha="right", fontsize=9.5,
                        color=MUTED)
        else:
            ax.annotate(r["label"], xy, xytext=(7, -3), textcoords="offset points", fontsize=9.5, color=MUTED)
    x = np.array([r["turn_recall_at_20"] for r in rows])
    y = np.array([r["accuracy"] for r in rows])
    k, b = np.polyfit(x, y, 1)
    rr = np.corrcoef(x, y)[0, 1]
    xs = np.linspace(x.min() - 2, x.max() + 0.8, 10)
    ax.plot(xs, k * xs + b, color=GREY, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.set_xlim(right=88)
    ax.text(0.98, 0.27, f"least-squares fit: +{k:.2f} points per recall point, r = {rr:.2f}",
            transform=ax.transAxes, fontsize=9, color=MUTED, va="center", ha="right")
    handles = [plt.Line2D([], [], marker="o", linestyle="", color=c, markeredgecolor="white", markersize=8, label=s)
               for s, c in SYSTEM_COLOUR.items() if any(r["system"] == s for r in rows)]
    handles += [plt.Line2D([], [], marker=WRITER_MARKER[w], linestyle="", color=MUTED, markersize=7,
                           label=f"writer {w}") for w in WRITERS]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    ax.set_xlabel("Turn recall@20 on answerable test questions, %")
    ax.set_ylabel("Answer accuracy, %")
    ax.set_title("LoCoMo: accuracy follows retrieval recall", loc="left", fontsize=12)
    save(fig, out, "fig8_recall_vs_accuracy", rows)


# fig9: does a larger writer help?
def fig_writer(runs: Path, out: Path) -> None:
    dense = per_question(runs / "dense-locomo-seed0-warm")
    rows = []
    for name, system, writer in MEMSYS:
        if not (runs / name / "metrics.json").exists():
            continue
        q = per_question(runs / name)
        d, lo, hi = paired(q, dense)
        rows.append({"system": system, "writer": writer, "accuracy": round(acc(q), 2), "diff_vs_dense": round(d, 2),
                     "ci_low": round(lo, 2), "ci_high": round(hi, 2)})
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.axhline(0, color=BLUE, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(2.05, 0.4, "dense retrieval", color=MUTED, fontsize=9, ha="right")
    for k, system in enumerate(("All-Mem", "Mem0", "A-Mem")):
        sub = [r for r in rows if r["system"] == system]
        xs = [WRITERS.index(r["writer"]) + (k - 1) * 0.08 for r in sub]
        c = SYSTEM_COLOUR[system]
        ax.plot(xs, [r["diff_vs_dense"] for r in sub], color=c, linewidth=1.6, label=system)
        for x, r in zip(xs, sub):
            ax.plot([x, x], [r["ci_low"], r["ci_high"]], color=c, linewidth=1, alpha=0.7)
            ax.scatter(x, r["diff_vs_dense"], marker=WRITER_MARKER[r["writer"]], color=c, s=50, edgecolor="white",
                       zorder=3)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Qwen3-8B", "gpt-oss-20b", "Qwen3-32B"])
    ax.set_xlabel("Memory writer")
    ax.set_ylabel("Accuracy vs dense, points (95% CI)")
    ax.set_title("A larger writer helps Mem0 only, and not past dense", loc="left", fontsize=12)
    ax.legend(frameon=False, fontsize=9, loc="lower left")
    ax.grid(axis="x", visible=False)
    save(fig, out, "fig9_writer_size", rows)


# fig10: the six retrieval plans on both datasets
def fig_plans(runs: Path, out: Path) -> None:
    plans = [("bm25", "BM25"), ("dense", "dense"), ("hybrid", "hybrid"), ("one_hop", "one-hop links"),
             ("bounded", "bounded"), ("summary_first", "summary-first")]
    rows = []
    for ds, dsl in (("locomo", "LoCoMo"), ("lme_s", "LongMemEval_S")):
        for p, label in plans:
            run = runs / f"{p}-{ds}-seed0-warm"
            if not (run / "metrics.json").exists():
                continue
            q = per_question(run)
            has_acc = any(r.get("correct") is not None for r in q.values())
            rows.append({"dataset": dsl, "plan": label, "turn_recall_at_20": round(recall(q), 2),
                         "accuracy": round(acc(q), 2) if has_acc else None})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, metric, title in ((axes[0], "turn_recall_at_20", "Turn recall@20, %"), (axes[1], "accuracy", "Accuracy, %")):
        for k, (dsl, c) in enumerate((("LoCoMo", BLUE), ("LongMemEval_S", ORANGE))):
            sub = [r for r in rows if r["dataset"] == dsl and r[metric] is not None]
            ys = [plans.index(next(p for p in plans if p[1] == r["plan"])) + (k - 0.5) * 0.36 for r in sub]
            ax.barh(ys, [r[metric] for r in sub], height=0.34, color=c, label=dsl)
            for y, r in zip(ys, sub):
                ax.text(r[metric] + 1, y, f"{r[metric]:.1f}", va="center", fontsize=7.5, color=MUTED)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlim(0, 105)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(plans)))
    axes[0].set_yticklabels([p[1] for p in plans])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(-0.05, -0.12), ncol=2)
    fig.suptitle("Six retrieval plans, test split", x=0.02, ha="left", fontsize=12)
    save(fig, out, "fig10_retrieval_plans", rows)


# fig11: how much evidence is enough? gold turns, top-k dense, whole history
def fig_evidence(runs: Path, out: Path) -> None:
    pts = [("gold_locomo", "gold turns"), ("dense-locomo-seed0-warm", "dense top-20"),
           ("hybrid-locomo-seed0-warm", "hybrid top-20"), ("bm25-locomo-seed0-warm", "BM25 top-20"),
           ("random_locomo", "random turns"), ("fullhist_locomo_2k", "last 2K tokens"),
           ("fullhist_locomo_16k", "last 16K tokens"), ("fullhist_locomo_all", "whole history")]
    rows = []
    for run, label in pts:
        if not (runs / run / "metrics.json").exists():
            continue
        q = per_question(runs / run)
        toks = [r["total_tokens"] for r in q.values() if r.get("total_tokens") is not None]
        rows.append({"run": run, "label": label, "mean_evidence_tokens": round(sum(toks) / len(toks), 1),
                     "accuracy": round(acc(q), 2)})
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for r in rows:
        c = GREY if r["run"] in ("gold_locomo", "random_locomo") else (ORANGE if "fullhist" in r["run"] else BLUE)
        ax.scatter(r["mean_evidence_tokens"], r["accuracy"], s=60, color=c, edgecolor="white", zorder=3)
        off = {"hybrid top-20": (6, -10), "dense top-20": (6, 3)}.get(r["label"], (6, -3))
        ax.annotate(r["label"], (r["mean_evidence_tokens"], r["accuracy"]), xytext=off,
                    textcoords="offset points", fontsize=9, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlabel("Mean evidence tokens given to the reader (log scale)")
    ax.set_ylabel("Answer accuracy, %")
    ax.set_title("LoCoMo: 700 retrieved tokens beat the whole history", loc="left", fontsize=12)
    save(fig, out, "fig11_evidence_size", rows)


# fig12: LongMemEval_S memory-system subset (100 questions)
def fig_lme_subset(runs: Path, out: Path) -> None:
    ids = set((runs.parent / "docs/final/lme_s_100_ids.txt").read_text().split())
    dense = {k: v for k, v in per_question(runs / "dense-lme_s-seed0-warm").items() if k in ids}
    rows = []
    for name, system in (("allmem_k20-lme_s_100", "All-Mem"), ("mem0-lme_s_100", "Mem0"),
                         ("amem_direct-lme_s_100", "A-Mem")):
        if not (runs / name / "metrics.json").exists():
            continue
        q = {k: v for k, v in per_question(runs / name).items() if k in ids}
        d, lo, hi = paired(q, dense)
        rows.append({"system": system, "n": len(q), "accuracy": round(acc(q), 2), "diff_vs_dense": round(d, 2),
                     "ci_low": round(lo, 2), "ci_high": round(hi, 2), "llm_tokens_per_turn": round(tokens_per_turn(runs / name), 0)})
    fig, ax = plt.subplots(figsize=(6.6, 2.6))
    for i, r in enumerate(rows):
        y = len(rows) - 1 - i
        c = SYSTEM_COLOUR[r["system"]]
        ax.plot([r["ci_low"], r["ci_high"]], [y, y], color=c, linewidth=2.2, solid_capstyle="round")
        ax.scatter(r["diff_vs_dense"], y, s=60, color=c, edgecolor="white", zorder=3)
        ax.text(r["ci_high"] + 0.8, y, f"{r['accuracy']:.0f}% ({r['diff_vs_dense']:+.0f})", va="center", fontsize=8.5,
                color=MUTED)
    ax.axvline(0, color=TEXT, linewidth=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["system"] for r in reversed(rows)])
    ax.set_xlabel(f"Accuracy vs dense ({acc(dense):.0f}%), points, writer Qwen3-8B")
    ax.set_title("LongMemEval_S, 100-question subset", loc="left", fontsize=12)
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig12_lme_s_subset", rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graphiti", type=Path, default=None, help="scored Graphiti run directory, if any")
    a = ap.parse_args()
    fig_forest(a.runs, a.out, a.graphiti)
    fig_per_type(a.runs, a.out)
    fig_recall_vs_accuracy(a.runs, a.out, a.graphiti)
    fig_writer(a.runs, a.out)
    fig_plans(a.runs, a.out)
    fig_evidence(a.runs, a.out)
    fig_lme_subset(a.runs, a.out)


if __name__ == "__main__":
    main()
