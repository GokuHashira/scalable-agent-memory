"""Tables for the update-stream experiments (H4 refresh policies, H5 index health, scaling).

Reads stream run directories written by `mem27.retrieval.stream` (or `stream_matrix`) and scored by
`mem27.eval.freshness`: each holds `maintenance.json` and `freshness.json`, optionally `index_health.jsonl`
and `bundles.jsonl`. Writes `<out>.md` and `<out>.json` with

  1. per plan x policy: Freshness@5 / @20 (overall, explicit, implicit change), stale_in@5, work per update
     (done during the stream, and including the work still outstanding at its end), summary tokens and
     embedded texts per update, retrieval latency with and without query-time refresh;
  2. the H4 verdict of every deferred policy against R0 of the same plan: freshness delta in points, work
     reduction in percent, and how many rankings actually changed (a policy that cannot change a plan's
     ranking is reported as such, not as a tie);
  3. index health: HNSW recall@10 against brute force by updates fed, for each rebuild setting (H5);
  4. scaling: build time, work per update, latency and memory by dataset size (R0 runs).

H4 criterion: Freshness@k no more than `tolerance` points below R0 and at least `min_reduction` percent less
work per update. "Work" can be read three ways and all three are reported: every maintenance millisecond per
update (embedding, BM25, vector index, summaries, links, plus refresh moved onto queries); the deferrable
milliseconds only (vector-index commit, summaries, links), since the embedding of the new note cannot be
deferred; and the count of refresh operations (summaries rebuilt + notes whose links were computed), which
does not depend on the machine. Each is given for the work done during the stream and with the work still
outstanding at its end added.

  python scripts/stream_report.py --runs runs/stream-synth_10k/* --data data/synth_10k --out docs/final/stream
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mem27.retrieval.plans import plan_name
from mem27.schema import read_jsonl

KS = (5, 20)
TOLERANCE_POINTS = 2.0
MIN_REDUCTION_PCT = 40.0
EXPOSURE_WINDOWS = (10, 100, 1000)


def _mean(values: list[float]) -> float | None:
    return float(np.mean(values)) if values else None


def freshness_summary(per_question: list[dict[str, Any]]) -> dict[str, Any]:
    """Freshness over the questions whose fact has a superseded version, overall and by kind of last change."""
    scored = [row for row in per_question if "fresh@5" in row]
    out: dict[str, Any] = {"n": len(scored)}
    splits = {
        "all": scored,
        "explicit": [r for r in scored if str(r.get("group", "")).endswith(":explicit")],
        "implicit": [r for r in scored if str(r.get("group", "")).endswith(":implicit")],
    }
    for name, rows in splits.items():
        out[f"n_{name}"] = len(rows)
        for k in KS:
            out[f"fresh@{k}_{name}"] = _mean([r[f"fresh@{k}"] for r in rows])
    out["stale_in@5"] = _mean([r["stale_in@5"] for r in scored])
    out["latest_in@5"] = _mean([r["latest_in@5"] for r in scored])
    return out


def label(row: dict[str, Any]) -> str:
    """Short run name: plan, policy (with the batch size for R2), index kind and rebuild period, version policy."""
    policy = row["policy"] + (f"(b={row['batch_size']})" if row["policy"] == "R2" and row.get("batch_size") else "")
    ann = row["ann"] + (f"(rebuild={row['rebuild_every']})" if row["ann"] == "hnsw" and row["rebuild_every"] else "")
    return f"{row['plan_name']} {policy} {ann} {row['version_policy']}"


def load_run(run_dir: str | Path) -> dict[str, Any] | None:
    """One row per run directory; None when the directory is not a finished stream run."""
    run_dir = Path(run_dir)
    if not (run_dir / "maintenance.json").exists():
        return None
    maint = json.loads((run_dir / "maintenance.json").read_text())
    fresh_path = run_dir / "freshness.json"
    fresh = json.loads(fresh_path.read_text()) if fresh_path.exists() else None
    per_question = fresh["per_question"] if fresh else []
    per_update = maint.get("per_update") or {}
    with_outstanding = maint.get("per_update_incl_outstanding") or {}
    emb = maint.get("embedding") or {}
    row: dict[str, Any] = {
        "run": run_dir.name,
        "run_dir": str(run_dir),
        "dataset": maint.get("dataset") or (fresh or {}).get("dataset") or "unknown",
        "plan": maint["plan"],
        "plan_name": plan_name(maint["plan"]),
        "policy": maint["policy"],
        "batch_size": maint.get("batch_size"),
        "ann": maint["ann"],
        "rebuild_every": maint.get("rebuild_every") or 0,
        "version_policy": maint.get("version_policy", "flag"),
        "components": maint.get("components"),
        "n_base_notes": maint["n_base_notes"],
        "n_updates": maint["n_updates"],
        "n_notes": maint["n_base_notes"] + maint["n_updates"],
        "n_questions": maint["n_questions"],
        "limit_updates": maint.get("limit_updates"),
        "scored": fresh is not None,
        "freshness": freshness_summary(per_question),
        "work_ms": maint["work_ms_per_update"],
        "work_ms_incl_outstanding": maint["work_ms_per_update_incl_outstanding"],
        "derived_ms": maint.get("derived_ms_per_update"),
        "derived_ms_incl_outstanding": maint.get("derived_ms_per_update_incl_outstanding"),
        "summary_tokens": maint["summary_tokens_per_update"],
        "summary_tokens_incl_outstanding": maint["summary_tokens_per_update_incl_outstanding"],
        "embedded_texts": per_update.get("embedded_texts"),
        "embedded_texts_incl_outstanding": with_outstanding.get("embedded_texts"),
        "refresh_ops": maint.get("refresh_ops_per_update"),
        "refresh_ops_incl_outstanding": maint.get("refresh_ops_per_update_incl_outstanding"),
        "insert_p50_ms": maint["insert_work_ms"]["p50"],
        "insert_p95_ms": maint["insert_work_ms"]["p95"],
        "latency_p50_ms": maint["retrieval_latency_ms"]["p50"],
        "latency_p95_ms": maint["retrieval_latency_ms"]["p95"],
        "latency_p50_ms_excl_refresh": maint["retrieval_latency_ms_excl_refresh"]["p50"],
        "latency_p95_ms_excl_refresh": maint["retrieval_latency_ms_excl_refresh"]["p95"],
        "build_ms": maint["build_ms"],
        "build_embed_live": bool(emb.get("base_notes_live")),
        "build_embed_ms": (maint.get("build_work") or {}).get("embed_ms") if emb.get("base_notes_live") else None,
        "base_batch_embed_ms_live": emb.get("base_batch_embed_ms_live"),
        "embedding_source": (
            "live"
            if emb.get("updates_live") and not emb.get("updates_cached")
            else "cache"
            if emb.get("updates_cached")
            else None
        ),
        "embed_ms_per_update_note": emb.get("live_ms_per_update_note") or emb.get("cached_ms_charged_per_note"),
        "full_rebuild_ms": maint.get("full_rebuild_ms"),
        "memory": maint.get("memory") or {},
        "wall_s": maint.get("wall_s"),
        "health": list(read_jsonl(run_dir / "index_health.jsonl")) if (run_dir / "index_health.jsonl").exists() else [],
    }
    row["label"] = label(row)
    row["_fresh"] = {k: {r["question_id"]: r[f"fresh@{k}"] for r in per_question if f"fresh@{k}" in r} for k in KS}
    row["_rankings"] = {}
    if (run_dir / "bundles.jsonl").exists():
        for bundle in read_jsonl(run_dir / "bundles.jsonl"):
            ranking = (bundle.get("trace") or {}).get("ranked_ids") or bundle["note_ids"]
            row["_rankings"][bundle["question_id"]] = ranking
    return row


def _reduction(policy_value: float | None, eager_value: float | None) -> float | None:
    if policy_value is None or not eager_value:
        return None
    return 100.0 * (1.0 - policy_value / eager_value)


WORK_BASES = ("all_ms", "deferrable_ms", "refresh_ops")  # the three readings of "maintenance work"
NO_COMPONENT = "n/a: the plan has no deferred component, the policy changes nothing"


def _passes(delta: float | None, reduction: float | None, tolerance: float, min_reduction: float) -> str:
    if delta is None or reduction is None:
        return "n/a"
    return "pass" if delta >= -tolerance and reduction >= min_reduction else "fail"


def h4_rows(
    rows: list[dict[str, Any]], tolerance: float = TOLERANCE_POINTS, min_reduction: float = MIN_REDUCTION_PCT
) -> list[dict[str, Any]]:
    """Every deferred-policy run against the R0 run of the same dataset, plan, index and version policy.

    Work reductions are given on three bases: all maintenance milliseconds, the deferrable milliseconds
    (vector-index commit, summaries, links) and the count of refresh operations (summaries rebuilt + notes whose
    links were computed), each for the work done during the stream and with the outstanding work added.
    """

    def setting(row: dict[str, Any]) -> tuple:
        return row["dataset"], row["plan"], row["ann"], row["rebuild_every"], row["version_policy"]

    eager = {setting(row): row for row in rows if row["policy"] == "R0"}
    out = []
    for row in rows:
        base = eager.get(setting(row))
        if row["policy"] == "R0" or base is None:
            continue
        fresh, fresh0 = row["freshness"], base["freshness"]
        deltas = {
            k: 100.0 * (fresh[f"fresh@{k}_all"] - fresh0[f"fresh@{k}_all"])
            if fresh.get(f"fresh@{k}_all") is not None and fresh0.get(f"fresh@{k}_all") is not None
            else None
            for k in KS
        }
        shared = sorted(set(row["_rankings"]) & set(base["_rankings"]))
        changed = [qid for qid in shared if row["_rankings"][qid] != base["_rankings"][qid]]
        top_changed, gained, lost = {}, {}, {}
        for k in KS:
            top_changed[k] = sum(1 for qid in shared if row["_rankings"][qid][:k] != base["_rankings"][qid][:k])
            mine, theirs = row["_fresh"][k], base["_fresh"][k]
            scored = [qid for qid in shared if qid in mine and qid in theirs]
            gained[k] = sum(1 for qid in scored if mine[qid] > theirs[qid])
            lost[k] = sum(1 for qid in scored if mine[qid] < theirs[qid])
        reductions = {
            "all_ms": _reduction(row["work_ms"], base["work_ms"]),
            "deferrable_ms": _reduction(row["derived_ms"], base["derived_ms"]),
            "refresh_ops": _reduction(row["refresh_ops"], base["refresh_ops"]),
        }
        reductions_all = {
            "all_ms": _reduction(row["work_ms_incl_outstanding"], base["work_ms_incl_outstanding"]),
            "deferrable_ms": _reduction(row["derived_ms_incl_outstanding"], base["derived_ms_incl_outstanding"]),
            "refresh_ops": _reduction(row["refresh_ops_incl_outstanding"], base["refresh_ops_incl_outstanding"]),
        }
        deferrable = bool(row["components"]) if row["components"] is not None else None
        verdicts: dict[str, Any] = {}
        for k in KS:
            for basis in WORK_BASES:
                for suffix, source in (("", reductions), ("_incl_outstanding", reductions_all)):
                    name = f"verdict@{k}_{basis}{suffix}"
                    verdicts[name] = (
                        NO_COMPONENT
                        if deferrable is False
                        else _passes(deltas[k], source[basis], tolerance, min_reduction)
                    )
        item = {
            "dataset": row["dataset"],
            "label": row["label"],
            "run": row["run"],
            "baseline_run": base["run"],
            "n_scored": fresh["n"],
            "policy_can_change_ranking": deferrable,
            "questions_compared": len(shared) if shared else None,
            "rankings_changed": len(changed) if shared else None,
            **verdicts,
            "_key": (row["plan"], row["policy"], row["batch_size"], row["ann"], row["rebuild_every"]),
            "_version": row["version_policy"],
            "_label": row["label"],
        }
        for k in KS:
            item[f"fresh@{k}"] = fresh.get(f"fresh@{k}_all")
            item[f"fresh@{k}_R0"] = fresh0.get(f"fresh@{k}_all")
            item[f"delta_fresh@{k}_points"] = deltas[k]
            item[f"top{k}_changed"] = top_changed[k] if shared else None
            item[f"fresh@{k}_gained"] = gained[k] if shared else None
            item[f"fresh@{k}_lost"] = lost[k] if shared else None
            # Identical top-k lists on every question: Freshness@k cannot differ, whatever the policy did.
            item[f"fresh@{k}_tie_by_construction"] = bool(shared) and top_changed[k] == 0
        for basis in WORK_BASES:
            item[f"{basis}_reduction_pct"] = reductions[basis]
            item[f"{basis}_reduction_pct_incl_outstanding"] = reductions_all[basis]
        out.append(item)
    return out


def family(dataset: str) -> str:
    """Datasets that differ only by seed suffix (`synth_10k`, `synth_10k_s1`) pool into one family."""
    return re.sub(r"_s\d+$", "", dataset)


def pooled_h4(
    h4: list[dict[str, Any]], tolerance: float = TOLERANCE_POINTS, min_reduction: float = MIN_REDUCTION_PCT
) -> list[dict[str, Any]]:
    """Mean and sd over seeds of the H4 deltas, for every setting run on at least two seeds."""
    groups: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for row in h4:
        groups[(family(row["dataset"]), row["_key"], row["_version"])].append(row)
    out = []
    for (fam, _, _), members in sorted(groups.items(), key=lambda item: str(item[0])):
        if len(members) < 2:
            continue
        pooled: dict[str, Any] = {
            "family": fam,
            "label": members[0]["_label"],
            "seeds": len(members),
            "datasets": sorted(m["dataset"] for m in members),
        }
        names = [f"delta_fresh@{k}_points" for k in KS] + [f"{basis}_reduction_pct" for basis in WORK_BASES]
        for name in names + [f"{basis}_reduction_pct_incl_outstanding" for basis in WORK_BASES]:
            values = [m[name] for m in members if m[name] is not None]
            pooled[name] = _mean(values)
            pooled[f"{name}_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        for k in KS:
            pooled[f"fresh@{k}_tie_by_construction"] = all(m[f"fresh@{k}_tie_by_construction"] for m in members)
            for basis in WORK_BASES:
                name = f"verdict@{k}_{basis}"
                if members[0]["policy_can_change_ranking"] is False:
                    pooled[name] = NO_COMPONENT
                else:
                    reduction = pooled[f"{basis}_reduction_pct"]
                    pooled[name] = _passes(pooled[f"delta_fresh@{k}_points"], reduction, tolerance, min_reduction)
                pooled[f"{name}_per_seed"] = [m[name].split(":")[0] for m in members]
        out.append(pooled)
    return out


def health_tables(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per HNSW run: recall@10 at each checkpoint, its change from first to last, and the ageing gap.

    Recall against brute force also moves with corpus size, so the first-to-last change alone does not show
    ageing. The ageing gap compares a run with the run of the same dataset that rebuilds most often, at the
    checkpoints where that reference graph was just rebuilt (`since_rebuild == 0`): same notes, fresh graph.
    """
    out = []
    for row in rows:
        if not row["health"]:
            continue
        key = next((name for name in row["health"][0] if name.startswith("recall@")), None)
        if key is None:
            continue
        points = [
            {
                "updates_fed": h["updates_fed"],
                "recall": h[key],
                "n_live": h.get("n_live"),
                "since_rebuild": h.get("since_rebuild"),
                "ann_rebuilds": h.get("ann_rebuilds"),
                "pending_ann": h.get("pending_ann"),
                "search_ms_per_query": h.get("search_ms_per_query"),
            }
            for h in row["health"]
        ]
        recalls = [p["recall"] for p in points]
        out.append(
            {
                "dataset": row["dataset"],
                "label": row["label"],
                "run": row["run"],
                "metric": key,
                "rebuild_every": row["rebuild_every"],
                "policy": row["policy"],
                "points": points,
                "recall_first": recalls[0],
                "recall_last": recalls[-1],
                "recall_min": min(recalls),
                "change_points": 100.0 * (recalls[-1] - recalls[0]),
                "ann_rebuilds": points[-1]["ann_rebuilds"],
                "fresh_build_reference": None,
                "fresh_checkpoints": 0,
                "ageing_gap_points_mean": None,
                "ageing_gap_points_worst": None,
            }
        )
    for dataset in {item["dataset"] for item in out}:
        runs = [item for item in out if item["dataset"] == dataset]
        rebuilt = [item for item in runs if item["rebuild_every"] and item["ann_rebuilds"]]
        if not rebuilt:
            continue
        reference = max(rebuilt, key=lambda item: item["ann_rebuilds"])
        fresh = {p["updates_fed"]: p for p in reference["points"] if p["updates_fed"] and p["since_rebuild"] == 0}
        for item in runs:
            if item is reference:
                continue
            # Same checkpoint and the same notes in the graph (a batched commit may lag behind): a paired comparison.
            gaps = [
                100.0 * (p["recall"] - fresh[p["updates_fed"]]["recall"])
                for p in item["points"]
                if p["updates_fed"] in fresh and p["n_live"] == fresh[p["updates_fed"]]["n_live"]
            ]
            item["fresh_build_reference"] = reference["label"]
            item["fresh_checkpoints"] = len(gaps)
            if gaps:
                item["ageing_gap_points_mean"] = float(np.mean(gaps))
                item["ageing_gap_points_worst"] = float(min(gaps))
    return out


def scaling_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """R0 runs with the default version policy, ordered by plan and index kind, then by dataset size."""
    picked = [r for r in rows if r["policy"] == "R0" and r["version_policy"] == "flag"]
    picked.sort(key=lambda r: (r["plan"], r["ann"], r["rebuild_every"], r["n_notes"], r["dataset"]))
    out = []
    for row in picked:
        embed_ms = row["build_embed_ms"] or 0.0
        out.append(
            {
                "dataset": row["dataset"],
                "label": row["label"],
                "n_base_notes": row["n_base_notes"],
                "n_updates": row["n_updates"],
                "n_notes": row["n_notes"],
                "build_s": row["build_ms"] / 1000.0,
                "build_embedded_live": row["build_embed_live"],
                "build_s_excl_embedding": (row["build_ms"] - embed_ms) / 1000.0,
                "base_batch_embed_s_live": None
                if row["base_batch_embed_ms_live"] is None
                else row["base_batch_embed_ms_live"] / 1000.0,
                "embed_ms_per_update_note": row["embed_ms_per_update_note"],
                "embedding_source": row["embedding_source"],
                "work_ms_per_update": row["work_ms"],
                "insert_p50_ms": row["insert_p50_ms"],
                "insert_p95_ms": row["insert_p95_ms"],
                "latency_p50_ms": row["latency_p50_ms_excl_refresh"],
                "latency_p95_ms": row["latency_p95_ms_excl_refresh"],
                "rss_mb_at_stream_end": row["memory"].get("rss_mb_at_stream_end"),
                "embedding_matrix_mb": row["memory"].get("embedding_matrix_mb"),
                "full_rebuild_s": None if row["full_rebuild_ms"] is None else row["full_rebuild_ms"] / 1000.0,
                "wall_s": row["wall_s"],
            }
        )
    return out


def exposure(dataset_dir: str | Path, questions_file: str = "questions_stream.jsonl") -> dict[str, Any]:
    """How many scored stream questions a deferred refresh could touch at all.

    A batched or lazy policy can only change the answer to a question whose latest-version note arrived shortly
    before it was asked. For each window W this counts the scored questions (fact has a superseded version)
    whose newest gold note is among the last W updates fed before the question.
    """
    dataset_dir = Path(dataset_dir)
    position, stamps = {}, []
    for count, update in enumerate(read_jsonl(dataset_dir / "updates.jsonl")):
        position[update["note"]["note_id"]] = count
        stamps.append(update["ts"])
    scored = gold_in_base = 0
    gaps = []
    for question in read_jsonl(dataset_dir / questions_file):
        if not (question.get("fact") or {}).get("superseded_note_ids"):
            continue
        scored += 1
        fed = bisect.bisect_right(stamps, question["question_date"])
        arrived = [position[nid] for nid in question["gold_note_ids"] if nid in position and position[nid] < fed]
        if arrived:
            gaps.append(fed - 1 - max(arrived))
        else:
            gold_in_base += 1
    return {
        "dataset": dataset_dir.name,
        "n_updates": len(stamps),
        "n_scored_questions": scored,
        "gold_only_in_base_corpus": gold_in_base,
        "gold_within_last_updates": {str(w): sum(1 for gap in gaps if gap < w) for w in EXPOSURE_WINDOWS},
    }


def _f(value: Any, digits: int = 1, scale: float = 1.0, signed: bool = False) -> str:
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return f"{value:,}"
    number = float(value) * scale
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _table(header: list[str], body: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header), *("| " + " | ".join(r) + " |" for r in body)]


def to_markdown(report: dict[str, Any]) -> str:
    rows, tol, need = report["runs"], report["criterion"]["tolerance_points"], report["criterion"]["min_reduction_pct"]
    lines = ["# Update-stream experiments: refresh policies (H4), index health (H5), scaling", ""]
    encoders = sorted({str(r.get("encoder")) for r in rows})
    lines += [
        f"{len(rows)} runs over {len({r['dataset'] for r in rows})} dataset(s); encoder: {', '.join(encoders)}. "
        "Freshness is in percent over the stream questions whose fact has a superseded version; work is "
        "milliseconds per update on the machine that ran the job.",
        "",
    ]
    cut = sorted({r["dataset"] for r in rows if r["limit_updates"] is not None})
    if cut:
        lines += [f"**Truncated streams (`--limit-updates`): {', '.join(cut)}. These are test runs, not results.**", ""]
    if any(str(r.get("encoder", "")).startswith("stub") for r in rows):
        lines += ["**Some runs use the stub encoder: their numbers are code-path checks, not results.**", ""]
    unscored = [r["run"] for r in rows if not r["scored"]]
    if unscored:
        lines += [f"Runs without `freshness.json` (freshness columns empty): {', '.join(unscored)}.", ""]

    for item in report["exposure"]:
        within = ", ".join(f"{n} within the last {w}" for w, n in item["gold_within_last_updates"].items())
        lines += [
            f"*{item['dataset']}*: {item['n_scored_questions']} scored stream questions; for "
            f"{item['gold_only_in_base_corpus']} the latest version is already in the base corpus (fresh under every "
            f"policy at build time). Latest version arrived shortly before the question: {within} updates. "
            "Only those questions can be changed by a refresh that is deferred for that many updates.",
            "",
        ]

    lines += ["## 1. Freshness and maintenance work per plan and policy", ""]
    header = [
        "dataset",
        "run",
        "n",
        "F@5",
        "F@5 expl",
        "F@5 impl",
        "F@20",
        "F@20 expl",
        "F@20 impl",
        "stale_in@5",
        "work ms/upd",
        "+outstanding",
        "deferrable ms/upd",
        "+outstanding",
        "summary tok/upd",
        "+outstanding",
        "embedded texts/upd",
        "refresh ops/upd",
        "+outstanding",
        "retrieval p50 / p95 ms",
        "excl. refresh p50 / p95 ms",
    ]
    body = []
    for r in rows:
        fr = r["freshness"]
        body.append(
            [
                r["dataset"],
                r["label"],
                _f(fr["n"]),
                _f(fr.get("fresh@5_all"), 1, 100),
                _f(fr.get("fresh@5_explicit"), 1, 100),
                _f(fr.get("fresh@5_implicit"), 1, 100),
                _f(fr.get("fresh@20_all"), 1, 100),
                _f(fr.get("fresh@20_explicit"), 1, 100),
                _f(fr.get("fresh@20_implicit"), 1, 100),
                _f(fr.get("stale_in@5"), 1, 100),
                _f(r["work_ms"], 3),
                _f(r["work_ms_incl_outstanding"], 3),
                _f(r["derived_ms"], 3),
                _f(r["derived_ms_incl_outstanding"], 3),
                _f(r["summary_tokens"], 1),
                _f(r["summary_tokens_incl_outstanding"], 1),
                _f(r["embedded_texts"], 2),
                _f(r["refresh_ops"], 3),
                _f(r["refresh_ops_incl_outstanding"], 3),
                f"{_f(r['latency_p50_ms'])} / {_f(r['latency_p95_ms'])}",
                f"{_f(r['latency_p50_ms_excl_refresh'])} / {_f(r['latency_p95_ms_excl_refresh'])}",
            ]
        )
    lines += _table(header, body)
    lines += [
        "",
        'n = scored questions (explicit + implicit last change). "+outstanding" adds the refresh work a deferred '
        'policy had not done when the stream ended. "deferrable" = vector-index commit + summaries + links; '
        '"refresh ops" = session summaries rebuilt + notes whose semantic links were computed (a count, so it '
        "does not depend on the machine or on timing noise). "
        "Embedding cost per update is measured when computed live and charged at that measured cost when the "
        "embedding comes from the cache (see section 4 for which run measured it).",
        "",
        f"## 2. H4: deferred policy vs eager (within {tol:g} points of R0 freshness, at least {need:g}% less work)",
        "",
    ]

    def pair(h: dict[str, Any], name: str, digits: int = 1) -> str:
        return f"{_f(h[name], digits)} / {_f(h[name + '_incl_outstanding'], digits)}"

    def verdict(h: dict[str, Any], k: int, suffix: str = "") -> str:
        cells = [h[f"verdict@{k}_{basis}{suffix}"] for basis in WORK_BASES]
        if cells[0].startswith("n/a:"):
            return cells[0]
        return " / ".join(cells) + (" †" if h[f"fresh@{k}_tie_by_construction"] else "")

    if report["h4"]:
        header = [
            "dataset",
            "run",
            "ΔF@5 pts",
            "ΔF@20 pts",
            "rankings changed",
            "top-5 / top-20 changed",
            "F@5 gained / lost",
            "F@20 gained / lost",
            "all ms −% (done / +outstanding)",
            "deferrable ms −%",
            "refresh ops −%",
            "verdict F@5",
            "verdict F@5 (+outstanding)",
            "verdict F@20",
        ]
        body = []
        for h in report["h4"]:
            compared = h["questions_compared"]
            body.append(
                [
                    h["dataset"],
                    h["label"],
                    _f(h["delta_fresh@5_points"], 1, signed=True),
                    _f(h["delta_fresh@20_points"], 1, signed=True),
                    "—" if compared is None else f"{h['rankings_changed']} / {compared}",
                    "—" if compared is None else f"{h['top5_changed']} / {h['top20_changed']}",
                    "—" if compared is None else f"{h['fresh@5_gained']} / {h['fresh@5_lost']}",
                    "—" if compared is None else f"{h['fresh@20_gained']} / {h['fresh@20_lost']}",
                    pair(h, "all_ms_reduction_pct"),
                    pair(h, "deferrable_ms_reduction_pct"),
                    pair(h, "refresh_ops_reduction_pct"),
                    verdict(h, 5),
                    verdict(h, 5, "_incl_outstanding"),
                    verdict(h, 20),
                ]
            )
        lines += _table(header, body)
        lines += [
            "",
            "Each verdict cell reads *all ms / deferrable ms / refresh ops*: the criterion applied with the work "
            "reduction measured on every maintenance millisecond, on the deferrable milliseconds only, and on the "
            "count of refresh operations. Work reductions are given as *done during the stream / with outstanding "
            'work added*. "rankings changed" counts questions whose ranked list differs from the R0 run of the '
            "same plan.",
            "",
            "† the top-k lists are identical to R0 on every question, so Freshness@k cannot differ: that freshness "
            "tie is by construction and the verdict rests on the work reduction alone. For one_hop and bounded this "
            "always holds at k=5, because their first five results are the hybrid anchors, which no link refresh "
            "changes; read their F@20 column.",
            "",
        ]
    else:
        lines += ["No deferred-policy run has an R0 run of the same plan, index and version policy to compare to.", ""]
    if report["h4_pooled"]:
        lines += ["### Pooled over seeds (mean ± sd)", ""]

        def spread(p: dict[str, Any], name: str, signed: bool = False) -> str:
            return f"{_f(p[name], 1, signed=signed)} ± {_f(p[name + '_sd'])}"

        body = [
            [
                p["family"],
                p["label"],
                str(p["seeds"]),
                spread(p, "delta_fresh@5_points", True),
                spread(p, "delta_fresh@20_points", True),
                spread(p, "all_ms_reduction_pct"),
                spread(p, "deferrable_ms_reduction_pct"),
                spread(p, "refresh_ops_reduction_pct"),
                verdict(p, 5),
                verdict(p, 20),
                ", ".join(p["verdict@5_all_ms_per_seed"]),
            ]
            for p in report["h4_pooled"]
        ]
        header = [
            "family",
            "run",
            "seeds",
            "ΔF@5 pts",
            "ΔF@20 pts",
            "all ms −%",
            "deferrable ms −%",
            "refresh ops −%",
            "verdict F@5 on means",
            "verdict F@20 on means",
            "F@5, all ms, per seed",
        ]
        lines += _table(header, body)
        lines += [
            "",
            "Pooled work reductions are for the work done during the stream (outstanding work not added).",
            "",
        ]

    lines += ["## 3. H5: HNSW recall@10 against brute force as updates are fed", ""]
    if report["index_health"]:
        for dataset in sorted({h["dataset"] for h in report["index_health"]}):
            runs = [h for h in report["index_health"] if h["dataset"] == dataset]
            fed = sorted({p["updates_fed"] for h in runs for p in h["points"]})
            body = []
            for count in fed:
                cells = []
                for h in runs:
                    point = next((p for p in h["points"] if p["updates_fed"] == count), None)
                    cells.append("—" if point is None else f"{point['recall']:.4f}")
                body.append([f"{count:,}", *cells])
            lines += [f"*{dataset}*", "", *_table(["updates fed", *(h["label"] for h in runs)], body), ""]
            body = [
                [
                    h["label"],
                    f"{h['recall_first']:.4f}",
                    f"{h['recall_last']:.4f}",
                    f"{h['recall_min']:.4f}",
                    _f(h["change_points"], 2, signed=True),
                    _f(h["ann_rebuilds"]),
                    _f(h["ageing_gap_points_mean"], 2, signed=True),
                    _f(h["ageing_gap_points_worst"], 2, signed=True),
                    _f(h["fresh_checkpoints"]) if h["fresh_build_reference"] else "—",
                    _f(h["points"][-1]["search_ms_per_query"], 3),
                ]
                for h in runs
            ]
            header = ["run", "first", "last", "min", "change first→last (pts)", "rebuilds"]
            header += ["gap to fresh build: mean (pts)", "worst (pts)", "checkpoints", "search ms/query (last)"]
            lines += [*_table(header, body), ""]
        lines += [
            "Probes are perturbed corpus rows (1,000 per checkpoint, drawn from the notes live at that point). "
            "Recall against brute force also moves with corpus size, so the first-to-last change is not ageing by "
            'itself. "Gap to fresh build" is the run\'s recall minus that of the most often rebuilt run of the same '
            "dataset at the checkpoints where that run's graph had just been rebuilt from scratch (same notes, new "
            "graph): a negative gap is recall lost to incremental insertion. Nothing is ever deleted from the graph "
            "in these streams (corrections are new notes), so this measures insert-only ageing.",
            "",
        ]
    else:
        lines += ["No run with `index_health.jsonl` (use `--ann hnsw`).", ""]

    lines += ["## 4. Scaling (R0 runs, version policy `flag`)", ""]
    header = [
        "dataset",
        "run",
        "notes at end",
        "build s",
        "of which base embedding (batch, live) s",
        "embedding source",
        "embed ms / update note",
        "work ms/upd",
        "insert p50 / p95 ms",
        "retrieval p50 / p95 ms",
        "RSS MB at stream end",
        "embedding matrix MB",
        "full rebuild s",
        "wall s",
    ]
    body = [
        [
            s["dataset"],
            s["label"],
            _f(s["n_notes"]),
            _f(s["build_s"]),
            _f(s["build_s"] - s["build_s_excl_embedding"]) if s["build_embedded_live"] else "(cached)",
            _f(s["embedding_source"]),
            _f(s["embed_ms_per_update_note"], 2),
            _f(s["work_ms_per_update"], 3),
            f"{_f(s['insert_p50_ms'], 2)} / {_f(s['insert_p95_ms'], 2)}",
            f"{_f(s['latency_p50_ms'])} / {_f(s['latency_p95_ms'])}",
            _f(s["rss_mb_at_stream_end"], 0),
            _f(s["embedding_matrix_mb"], 0),
            _f(s["full_rebuild_s"]),
            _f(s["wall_s"], 0),
        ]
        for s in report["scaling"]
    ]
    lines += _table(header, body)
    lines += [
        "",
        "Build time of a run that reused cached embeddings excludes the embedding of the base corpus; the run "
        "marked `live` measured it. RSS is that of the whole process at the end of the run's stream; when several "
        "runs share one process it includes the shared encoder and the embedding cache. Retrieval latency here "
        "excludes query-time refresh.",
        "",
    ]
    return "\n".join(lines)


def _encoder_of(run_dir: Path) -> str | None:
    path = run_dir / "config.resolved.yaml"
    if not path.exists():
        return None
    match = re.search(r"^encoder_name:\s*(.+)$", path.read_text(), flags=re.MULTILINE)
    return match.group(1).strip() if match else None


def build_report(
    run_dirs: list[str | Path],
    data_dirs: list[str | Path] | None = None,
    questions_file: str = "questions_stream.jsonl",
    tolerance: float = TOLERANCE_POINTS,
    min_reduction: float = MIN_REDUCTION_PCT,
) -> dict[str, Any]:
    rows = []
    for run_dir in sorted({Path(d) for d in run_dirs}):
        row = load_run(run_dir)
        if row is not None:
            row["encoder"] = _encoder_of(run_dir)
            rows.append(row)
    if not rows:
        raise ValueError("no stream run found: pass directories that contain maintenance.json")
    rows.sort(key=lambda r: (r["dataset"], r["plan"], r["ann"], r["rebuild_every"], r["version_policy"], r["policy"]))
    h4 = h4_rows(rows, tolerance, min_reduction)
    pooled = pooled_h4(h4, tolerance, min_reduction)
    public = [{k: v for k, v in row.items() if not k.startswith("_") and k != "health"} for row in rows]
    return {
        "criterion": {"tolerance_points": tolerance, "min_reduction_pct": min_reduction, "k": 5},
        "runs": public,
        "h4": [{k: v for k, v in row.items() if not k.startswith("_")} for row in h4],
        "h4_pooled": pooled,
        "index_health": health_tables(rows),
        "scaling": scaling_rows(rows),
        "exposure": [exposure(d, questions_file) for d in (data_dirs or [])],
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description="Tables for stream runs: freshness vs work, index health, scaling.")
    parser.add_argument("--runs", required=True, nargs="+", help="stream run directories (others are skipped)")
    parser.add_argument("--data", nargs="*", default=[], help="dataset dirs, to count questions a deferral can touch")
    parser.add_argument("--questions-file", default="questions_stream.jsonl")
    parser.add_argument("--tolerance", type=float, default=TOLERANCE_POINTS, help="freshness points below R0 allowed")
    parser.add_argument("--min-reduction", type=float, default=MIN_REDUCTION_PCT, help="percent less work required")
    parser.add_argument("--out", required=True, help="output prefix; writes <out>.md and <out>.json")
    args = parser.parse_args(argv)
    report = build_report(args.runs, args.data, args.questions_file, args.tolerance, args.min_reduction)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_name(out.name + ".json").write_text(json.dumps(report, indent=2))
    out.with_name(out.name + ".md").write_text(to_markdown(report))
    print(f"wrote {out}.md and {out}.json: {len(report['runs'])} runs, {len(report['h4'])} H4 comparisons")
    return report
