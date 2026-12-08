"""Figures for the final report and slides, drawn from saved run outputs (no model, no GPU).

  MPLCONFIGDIR=<writable dir> PYTHONPATH=src:. python scripts/figs/make_figures.py --out docs/final/figs

  fig1_accuracy_vs_cost   LoCoMo answer accuracy against LLM tokens spent per ingested turn, per system and writer
  fig2_deferred_work      maintenance time per update, eager against deferred refresh, by plan and corpus size
  fig3_scaling            retrieval latency and HNSW recall against corpus size
  fig4_routing            encodings skipped against turn recall for the BM25-margin rule
  fig5_latency            warm retrieval latency per plan

Each figure is written as .png and .svg together with a .csv of the plotted values.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical colours in fixed order (entity -> colour, never by rank); text stays in the text inks.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SYSTEM_COLOUR = {"Retrieval only": BLUE, "All-Mem": ORANGE, "Mem0": AQUA, "A-Mem": YELLOW, "Graphiti": MAGENTA}
WRITER_MARKER = {"none": "o", "Qwen3-8B": "o", "gpt-oss-20b": "s", "Qwen3-32B": "D"}

plt.rcParams.update(
    {
        "font.size": 11,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": TEXT,
        "text.color": TEXT,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "figure.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def save(fig, out: Path, name: str, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png")
    fig.savefig(out / f"{name}.svg")
    plt.close(fig)
    if rows:
        with (out / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"wrote {out / name}.png/.svg/.csv ({len(rows)} rows)")


def accuracy(run: Path, split: str = "test") -> tuple[float, float, int]:
    """Accuracy in percent, half-width of a 95% normal interval, and the number of questions."""
    rows = [r for r in json.loads((run / "metrics.json").read_text())["per_question"] if r.get("split") == split]
    correct = [float(r["correct"]) for r in rows if r.get("correct") is not None]
    p = sum(correct) / len(correct)
    return 100 * p, 100 * 1.96 * math.sqrt(p * (1 - p) / len(correct)), len(correct)


def llm_tokens_per_turn(run: Path) -> float:
    path = run / "maintenance.json"
    if not path.exists():
        return 0.0
    per_turn = json.loads(path.read_text())["per_turn"]
    return per_turn.get("llm_prompt_tokens_per_turn", 0.0) + per_turn.get("llm_completion_tokens_per_turn", 0.0)


LOCOMO_ROWS = [  # (run directory, system, variant, writer)
    ("dense-locomo-seed0-warm", "Retrieval only", "dense", "none"),
    ("hybrid-locomo-seed0-warm", "Retrieval only", "hybrid", "none"),
    ("bm25-locomo-seed0-warm", "Retrieval only", "BM25", "none"),
    ("allmem_k20-locomo", "All-Mem", "same budget", "Qwen3-8B"),
    ("allmem_k20-gptoss20b-locomo", "All-Mem", "same budget", "gpt-oss-20b"),
    ("allmem_k20-qwen32b-locomo", "All-Mem", "same budget", "Qwen3-32B"),
    ("mem0-locomo", "Mem0", "", "Qwen3-8B"),
    ("mem0-gptoss20b-locomo", "Mem0", "", "gpt-oss-20b"),
    ("mem0-qwen32b-locomo", "Mem0", "", "Qwen3-32B"),
    ("amem_direct-v2-locomo", "A-Mem", "direct hits", "Qwen3-8B"),
    ("amem_direct-gptoss20b-locomo", "A-Mem", "direct hits", "gpt-oss-20b"),
    ("amem_direct-qwen32b-locomo", "A-Mem", "direct hits", "Qwen3-32B"),
    ("graphiti-locomo-t1", "Graphiti", "", "Qwen3-8B"),  # graphiti-core 0.31.2 build, scored with the shared reader and judge
]


def fig_accuracy_vs_cost(runs: Path, out: Path) -> None:
    rows = []
    for name, system, variant, writer in LOCOMO_ROWS:
        run = runs / name
        if not (run / "metrics.json").exists():
            continue
        acc, half, n = accuracy(run)
        rows.append(
            {
                "run": name,
                "system": system,
                "variant": variant,
                "writer": writer,
                "accuracy": round(acc, 2),
                "ci95_half_width": round(half, 2),
                "n_questions": n,
                "llm_tokens_per_ingested_turn": round(llm_tokens_per_turn(run), 1),
            }
        )
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    floor = 10.0  # zero LLM tokens is drawn at the left edge of the log axis and labelled "0"
    dense = next(r for r in rows if r["run"].startswith("dense"))
    ax.axhline(dense["accuracy"], color=BLUE, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
    ax.text(700, dense["accuracy"] + 0.3, "dense retrieval", color=MUTED, fontsize=9, ha="center", va="bottom")
    for r in rows:
        x = max(r["llm_tokens_per_ingested_turn"], floor)
        ax.errorbar(x, r["accuracy"], yerr=r["ci95_half_width"], color=MUTED, linewidth=1, capsize=0, zorder=2)
        ax.scatter(
            x,
            r["accuracy"],
            s=70,
            marker=WRITER_MARKER[r["writer"]],
            color=SYSTEM_COLOUR[r["system"]],
            edgecolor="white",
            linewidth=1.5,
            zorder=3,
        )
    labels = {
        "Retrieval only": "dense\nhybrid\nBM25",
        "All-Mem": "All-Mem",
        "Mem0": "Mem0",
        "A-Mem": "A-Mem\n(direct hits)",
        "Graphiti": "Graphiti",
    }
    for system, label in labels.items():  # one direct label per group, in text ink, above the group
        members = [r for r in rows if r["system"] == system]
        if not members:
            continue
        x = max(max(r["llm_tokens_per_ingested_turn"] for r in members), floor)
        y = max(r["accuracy"] + r["ci95_half_width"] for r in members)
        if system == "Retrieval only":
            for r in members:  # each retrieval-only point is named beside it
                nudge = {"dense": 0.5, "hybrid": -0.5}.get(r["variant"], 0.0)
                ax.text(x * 1.3, r["accuracy"] + nudge, r["variant"], ha="left", va="center", fontsize=10)
        elif system == "Graphiti":  # beside its point, clear of Mem0's interval at the same cost
            ax.text(x * 1.15, members[0]["accuracy"], label, ha="left", va="center", fontsize=10)
        else:
            ax.text(x, y + 0.4, label, ha="center", va="bottom", fontsize=10)
    ax.set_xscale("log")
    ax.set_xlim(floor / 1.8, 3e4)
    ax.set_xticks([floor, 100, 1000, 10000])
    ax.set_xticklabels(["0", "100", "1,000", "10,000"])
    ax.minorticks_off()
    ax.set_xlabel("LLM tokens spent per ingested turn (log scale; 0 = no LLM in the write path)")
    ax.set_ylabel("Answer accuracy, % (95% interval)")
    ax.set_title("LoCoMo: answer accuracy against the cost of maintaining memory", loc="left", fontsize=12)
    system_handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=c, markeredgecolor="white", markersize=9, label=s)
        for s, c in SYSTEM_COLOUR.items()
        if any(r["system"] == s for r in rows)
    ]
    writers = [w for w in ("Qwen3-8B", "gpt-oss-20b", "Qwen3-32B") if any(r["writer"] == w for r in rows)]
    writer_handles = [
        plt.Line2D([], [], marker=WRITER_MARKER[w], linestyle="", color=MUTED, markersize=8, label=f"writer {w}")
        for w in writers
    ]
    ax.set_ylim(49.5, 68.5)
    ax.legend(
        handles=system_handles + writer_handles,
        frameon=False,
        fontsize=9,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=4,
    )
    save(fig, out, "fig1_accuracy_vs_cost", rows)


def fig_deferred_work(stream: dict, out: Path) -> None:
    by = defaultdict(list)  # (plan, size, policy family) -> work ms per update, one value per seed
    for run in stream["runs"]:
        if (
            run["version_policy"] != "flag"
            or run["ann"] != "flat"
            or run["plan_name"] not in ("summary_first", "bounded")
        ):
            continue
        policy = run["policy"]
        if policy == "R2" and run.get("batch_size") != 100:
            continue
        if policy not in ("R0", "R1", "R2"):
            continue
        by[(run["plan_name"], run["n_notes"], policy)].append(run["work_ms_incl_outstanding"])
    rows = [
        {
            "plan": plan,
            "notes": notes,
            "policy": policy,
            "work_ms_per_update_mean": round(sum(v) / len(v), 3),
            "seeds": len(v),
        }
        for (plan, notes, policy), v in sorted(by.items())
    ]
    titles = {"summary_first": "Summary-first (defers summary refresh)", "bounded": "Bounded (defers link refresh)"}
    names = {"R0": "eager", "R1": "lazy", "R2": "batched (100)"}
    colours = {"R0": BLUE, "R1": ORANGE, "R2": AQUA}
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0), sharey=True)
    for ax, plan in zip(axes, ("summary_first", "bounded"), strict=True):
        sizes = sorted({r["notes"] for r in rows if r["plan"] == plan and r["seeds"] >= 3})
        width = 0.24
        for j, policy in enumerate(("R0", "R1", "R2")):
            for i, size in enumerate(sizes):
                value = next(
                    (
                        r["work_ms_per_update_mean"]
                        for r in rows
                        if (r["plan"], r["notes"], r["policy"]) == (plan, size, policy)
                    ),
                    None,
                )
                if value is None:
                    continue
                x = i + (j - 1) * (width + 0.02)
                ax.bar(x, value, width=width, color=colours[policy], label=names[policy] if i == 0 else None)
                ax.text(x, value + 0.5, f"{value:.0f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(range(len(sizes)))
        ax.set_xticklabels([f"{s // 1000}K notes" for s in sizes])
        ax.set_title(titles[plan], loc="left", fontsize=11)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Maintenance per update, ms\n(mean of 3 seeds, incl. outstanding work)")
    axes[1].legend(
        *axes[0].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper left", title="Refresh policy"
    )
    axes[0].set_ylim(0, max(r["work_ms_per_update_mean"] for r in rows) * 1.28)
    fig.suptitle("Deferring maintenance pays only where there is something to defer", x=0.01, ha="left", fontsize=12)
    save(fig, out, "fig2_deferred_work", rows)


def fig_scaling(stream: dict, out: Path) -> None:
    latency = defaultdict(list)
    for row in stream["scaling"]:
        label = row["label"]
        if label.startswith("dense R0 flat"):
            latency[("exact search", row["n_notes"])].append(row["latency_p50_ms"])
        elif label.startswith("dense R0 hnsw flag"):
            latency[("HNSW", row["n_notes"])].append(row["latency_p50_ms"])
    recall = defaultdict(list)
    for row in stream["index_health"]:
        if row["label"].startswith("dense R0 hnsw flag"):
            notes = next(
                r["n_notes"] for r in stream["runs"] if r["run"] == row["run"] and r["dataset"] == row["dataset"]
            )
            recall[("start of stream", notes)].append(100 * row["recall_first"])
            recall[("end of stream", notes)].append(100 * row["recall_last"])
    rows = [
        {"panel": "latency_p50_ms", "series": s, "notes": n, "mean": round(sum(v) / len(v), 3), "runs": len(v)}
        for (s, n), v in sorted(latency.items())
    ] + [
        {"panel": "hnsw_recall_at_10_pct", "series": s, "notes": n, "mean": round(sum(v) / len(v), 2), "runs": len(v)}
        for (s, n), v in sorted(recall.items())
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9))
    for ax, panel, series, ylabel, title in (
        (
            axes[0],
            "latency_p50_ms",
            ("exact search", "HNSW"),
            "Median retrieval latency, ms",
            "Dense retrieval latency",
        ),
        (
            axes[1],
            "hnsw_recall_at_10_pct",
            ("start of stream", "end of stream"),
            "Recall@10 against exact search, %",
            "HNSW recall as updates arrive",
        ),
    ):
        for series_name, colour in zip(series, (BLUE, ORANGE), strict=True):
            points = sorted((r["notes"], r["mean"]) for r in rows if r["panel"] == panel and r["series"] == series_name)
            if not points:
                continue
            xs, ys = zip(*points, strict=True)
            ax.plot(
                xs, ys, color=colour, linewidth=2, marker="o", markersize=7, markeredgecolor="white", label=series_name
            )
            ax.text(xs[-1] * 1.12, ys[-1], f"{series_name}\n{ys[-1]:.0f}", va="center", fontsize=9)
        ax.set_xscale("log")
        sizes = sorted({r["notes"] for r in rows if r["panel"] == panel})
        ax.set_xticks(sizes)
        ax.set_xticklabels([f"{s // 1000}K" if s < 1_000_000 else f"{s // 1_000_000}M" for s in sizes])
        ax.minorticks_off()
        ax.set_xlim(sizes[0] / 1.5, sizes[-1] * 3.2)
        ax.set_xlabel("Notes in memory (log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=11)
        ax.legend(frameon=False, fontsize=9, loc="best")
    axes[0].set_ylim(bottom=0)
    fig.tight_layout()
    save(fig, out, "fig3_scaling", rows)


def fig_routing(final: Path, out: Path) -> None:
    """Skip rate against turn recall for the BM25-margin rule, with the AgentIR threshold and the oracle marked."""
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=False)
    for ax, (key, title) in zip(axes, (("lme_s", "LongMemEval_S"), ("locomo", "LoCoMo")), strict=True):
        data = json.loads((final / f"skip_cascade_{key}_dense.json").read_text())
        curve = sorted((c["skip_rate"], c["turn_recall@20"]) for c in data["curves"]["bm25_margin"])
        xs, ys = zip(*curve, strict=True)
        ax.plot([100 * x for x in xs], ys, color=BLUE, linewidth=2, label="BM25-margin rule, all thresholds")
        policies = {p["policy"]: p for p in data["policies"]}
        full = policies["always full"]["turn_recall@20"]["value"]
        ax.axhline(full, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.text(1, full + 0.004, "always dense", color=MUTED, fontsize=9, va="bottom")
        agentir = next(p for name, p in policies.items() if "AgentIR" in name)
        oracle = next(p for name, p in policies.items() if name.startswith("oracle"))
        for policy, colour, marker, label in (
            (agentir, ORANGE, "o", "AgentIR threshold (0.10)"),
            (oracle, AQUA, "D", "oracle"),
        ):
            x, y = 100 * policy["skip_rate"], policy["turn_recall@20"]["value"]
            ax.scatter(x, y, s=80, color=colour, marker=marker, edgecolor="white", linewidth=1.5, zorder=3, label=label)
            ax.text(x + 2.5, y, f"{x:.0f}% skipped\nrecall {y:.3f}", fontsize=9, va="center")
            rows.append(
                {"dataset": key, "point": label, "skip_rate_pct": round(x, 1), "turn_recall_at_20": round(y, 4)}
            )
        rows += [
            {"dataset": key, "point": "curve", "skip_rate_pct": round(100 * x, 1), "turn_recall_at_20": round(y, 4)}
            for x, y in curve
        ]
        ax.set_xlim(0, 100)
        ax.set_xlabel("Query encodings skipped, %")
        ax.set_ylabel("Turn recall@20")
        ax.set_title(title, loc="left", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left")
    fig.suptitle("Skipping the encoder with a BM25-margin rule costs recall", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    save(fig, out, "fig4_routing", rows)


def fig_latency(runs: Path, out: Path) -> None:
    """Warm median latency per plan on one H100, for both datasets."""
    order = ["bm25", "dense", "hybrid", "summary_first", "one_hop", "bounded", "hybrid_mmr", "hybrid_rerank"]
    names = {
        "bm25": "BM25",
        "dense": "dense",
        "hybrid": "hybrid",
        "summary_first": "summary-first",
        "one_hop": "one-hop",
        "bounded": "bounded",
        "hybrid_mmr": "hybrid + MMR",
        "hybrid_rerank": "hybrid + rerank",
    }
    rows = []
    for key, label in (("locomo", "LoCoMo"), ("lme_s", "LongMemEval_S")):
        path = runs / f"latency-{key}" / "latency.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text())["summary"]
        for plan in order:
            if plan in summary:
                rows.append(
                    {
                        "dataset": label,
                        "plan": names[plan],
                        "warm_p50_ms": round(summary[plan]["warm_p50_ms"]["median"], 2),
                        "warm_p95_ms": round(summary[plan]["warm_p95_ms"]["median"], 2),
                        "cold_first_ms": round(summary[plan]["cold_first_ms"]["median"], 1),
                        "qps_1_client": round(summary[plan]["c_low_qps"]["median"], 1),
                        "qps_3_clients": round(summary[plan]["c_high_qps"]["median"], 1),
                    }
                )
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    datasets = [d for d in ("LoCoMo", "LongMemEval_S") if any(r["dataset"] == d for r in rows)]
    height = 0.36
    for j, (dataset, colour) in enumerate(zip(datasets, (BLUE, ORANGE), strict=False)):
        for i, plan in enumerate(order):
            value = next((r["warm_p50_ms"] for r in rows if r["dataset"] == dataset and r["plan"] == names[plan]), None)
            if value is None:
                continue
            y = i + (j - 0.5) * (height + 0.03)
            ax.barh(y, value, height=height, color=colour, label=dataset if i == 0 else None)
            ax.text(value + 0.8, y, f"{value:.1f}", va="center", fontsize=9)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[p] for p in order])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Warm retrieval latency, median ms (one H100, one client)")
    ax.set_title("One retrieval costs about one embedding call", loc="left", fontsize=12)
    ax.set_xlim(0, max(r["warm_p50_ms"] for r in rows) * 1.15)
    ax.legend(frameon=False, fontsize=9, loc="center right")
    save(fig, out, "fig5_latency", rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Draw the report figures from saved outputs.")
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--stream", default="docs/final/stream_results.json")
    parser.add_argument("--final", default="docs/final", help="directory with the skip_cascade_*.json files")
    parser.add_argument("--out", default="docs/final/figs")
    args = parser.parse_args(argv)
    out = Path(args.out)
    fig_accuracy_vs_cost(Path(args.runs), out)
    stream = json.loads(Path(args.stream).read_text())
    fig_deferred_work(stream, out)
    fig_scaling(stream, out)
    fig_routing(Path(args.final), out)
    fig_latency(Path(args.runs), out)


if __name__ == "__main__":
    main()
