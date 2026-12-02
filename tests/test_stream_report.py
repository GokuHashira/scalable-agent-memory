"""Stream report: freshness splits, the H4 verdict against R0, index-health and scaling tables, on hand-made
run directories; plus one end-to-end pass of the matrix driver (stub encoder) through scorer and report."""

import json

import pytest

from mem27.data.synth import SynthConfig, generate
from mem27.retrieval import stream_matrix, stream_report
from mem27.schema import write_jsonl

QUESTIONS = [f"q{i}" for i in range(10)]  # q0-q4 explicit, q5-q7 implicit, q8-q9 not scored (no superseded note)


def make_run(
    root,
    name,
    plan,
    policy,
    fresh5,
    work,
    *,
    dataset="synth_t",
    derived=None,
    ops=1.0,
    outstanding=0.0,
    components=("summary",),
    ann="flat",
    rebuild_every=0,
    version="flag",
    rankings=None,
    health=None,
    n_base=100,
    scored=True,
):
    """A run directory with exactly the files the report reads. `fresh5` lists fresh@5 of q0..q7."""
    run = root / dataset / name
    run.mkdir(parents=True)
    derived = work / 2 if derived is None else derived
    maintenance = {
        "dataset": dataset,
        "plan": plan,
        "policy": policy,
        "batch_size": 100,
        "ann": ann,
        "rebuild_every": rebuild_every,
        "version_policy": version,
        "components": list(components),
        "n_base_notes": n_base,
        "n_updates": 50,
        "n_questions": len(QUESTIONS),
        "limit_updates": None,
        "build_ms": 3000.0,
        "build_work": {"embed_ms": 2000.0},
        "embedding": {"base_notes_live": n_base if policy == "R0" else 0, "updates_live": 50, "updates_cached": 0},
        "insert_work_ms": {"mean": work, "p50": work, "p95": 2 * work, "total": 50 * work},
        "work_ms_per_update": work,
        "work_ms_per_update_incl_outstanding": work + outstanding,
        "derived_ms_per_update": derived,
        "derived_ms_per_update_incl_outstanding": derived + outstanding,
        "refresh_ops_per_update": ops,
        "refresh_ops_per_update_incl_outstanding": ops + outstanding / 10,
        "per_update": {"embedded_texts": 2.0},
        "per_update_incl_outstanding": {"embedded_texts": 2.0},
        "summary_tokens_per_update": 10.0,
        "summary_tokens_per_update_incl_outstanding": 12.0,
        "retrieval_latency_ms": {"mean": 9.0, "p50": 8.0, "p95": 30.0, "total": 90.0},
        "retrieval_latency_ms_excl_refresh": {"mean": 6.0, "p50": 5.0, "p95": 7.0, "total": 60.0},
        "full_rebuild_ms": 4000.0 if policy == "R0" else None,
        "memory": {"rss_mb_at_stream_end": 512.0, "embedding_matrix_mb": 64.0},
        "wall_s": 12.0,
    }
    (run / "maintenance.json").write_text(json.dumps(maintenance))
    if scored:
        rows = []
        for i, qid in enumerate(QUESTIONS):
            row = {"question_id": qid, "group": "supersede:explicit" if i < 5 else "supersede:implicit"}
            if i < 8:
                value = float(fresh5[i])
                row.update({"fresh@5": value, "fresh@20": 1.0, "stale_in@5": 1.0 - value, "latest_in@5": value})
            else:
                row["group"] = "no_change"
            rows.append(row)
        (run / "freshness.json").write_text(json.dumps({"dataset": dataset, "per_question": rows}))
    rankings = rankings or {}
    bundles = [
        {"question_id": qid, "note_ids": ["a"], "trace": {"ranked_ids": rankings.get(qid, ["a", "b", "c"])}}
        for qid in QUESTIONS
    ]
    write_jsonl(run / "bundles.jsonl", bundles)
    if health:
        rows = [
            {
                "updates_fed": fed,
                "recall@10": recall,
                "n_live": n_base + fed,
                "ann_rebuilds": rebuilds,
                "since_rebuild": 0 if rebuild_every else fed,
            }
            for fed, recall, rebuilds in health
        ]
        write_jsonl(run / "index_health.jsonl", rows)
    return run


@pytest.fixture
def runs(tmp_path):
    eager = [1, 1, 1, 1, 0, 1, 0, 0]  # 5/8 fresh: explicit 4/5, implicit 1/3
    declining = [(0, 0.99, 0), (25, 0.97, 0), (50, 0.95, 0)]
    rebuilt = [(0, 0.99, 0), (25, 0.98, 1), (50, 0.99, 2)]
    return [
        make_run(tmp_path, "sf-R0", "p3", "R0", eager, 10.0, derived=6.0),
        # same freshness, 60% less work, one ranking differs inside the top 5
        make_run(
            tmp_path,
            "sf-R1",
            "p3",
            "R1",
            eager,
            4.0,
            derived=0.5,
            ops=0.2,
            outstanding=3.0,
            rankings={"q9": ["a", "c", "b"]},
        ),
        # one question lost (-12.5 points) although the work drops by 70%
        make_run(tmp_path, "sf-R2", "p3", "R2", [1, 1, 1, 0, 0, 1, 0, 0], 3.0, rankings={"q3": ["z", "b", "c"]}),
        make_run(tmp_path, "hy-R0", "p2", "R0", eager, 5.0, components=()),
        make_run(tmp_path, "hy-R1", "p2", "R1", eager, 5.0, components=()),
        make_run(
            tmp_path,
            "bo-R0",
            "p5",
            "R0",
            eager,
            10.0,
            derived=2.0,
            components=("links",),
            rankings={"q1": ["a", "b", "c", "d", "e", "f"]},
        ),
        # links refreshed lazily: only the tail of the ranking moves, the top 5 (the anchors) cannot
        make_run(
            tmp_path,
            "bo-R1",
            "p5",
            "R1",
            eager,
            9.0,
            derived=1.0,
            ops=0.5,
            components=("links",),
            rankings={"q1": ["a", "b", "c", "d", "e", "x"]},
        ),
        make_run(tmp_path, "de-hnsw", "p1", "R0", eager, 6.0, components=("ann",), ann="hnsw", health=declining),
        make_run(
            tmp_path,
            "de-hnsw-rb",
            "p1",
            "R0",
            eager,
            9.0,
            components=("ann",),
            ann="hnsw",
            rebuild_every=25,
            health=rebuilt,
        ),
    ]


def test_freshness_splits_and_work_columns(runs):
    report = stream_report.build_report(runs)
    row = next(r for r in report["runs"] if r["run"] == "sf-R0")
    fresh = row["freshness"]
    assert (fresh["n"], fresh["n_explicit"], fresh["n_implicit"]) == (8, 5, 3)  # unscored questions are left out
    assert fresh["fresh@5_all"] == pytest.approx(5 / 8) and fresh["fresh@5_explicit"] == pytest.approx(4 / 5)
    assert fresh["fresh@5_implicit"] == pytest.approx(1 / 3) and fresh["stale_in@5"] == pytest.approx(3 / 8)
    assert row["label"] == "summary_first R0 flat flag" and row["work_ms"] == 10.0 and row["derived_ms"] == 6.0
    assert row["latency_p95_ms"] == 30.0 and row["latency_p95_ms_excl_refresh"] == 7.0
    assert row["embedded_texts"] == 2.0 and row["summary_tokens_incl_outstanding"] == 12.0 and row["refresh_ops"] == 1.0


def test_h4_verdicts_against_the_eager_run_of_the_same_plan(runs):
    h4 = {h["run"]: h for h in stream_report.build_report(runs)["h4"]}
    assert set(h4) == {"sf-R1", "sf-R2", "hy-R1", "bo-R1"}  # R0 runs are baselines; the HNSW runs have no deferred twin

    lazy = h4["sf-R1"]
    assert lazy["baseline_run"] == "sf-R0" and lazy["delta_fresh@5_points"] == 0.0
    assert lazy["all_ms_reduction_pct"] == pytest.approx(60.0)
    assert lazy["all_ms_reduction_pct_incl_outstanding"] == pytest.approx(30.0)
    assert lazy["deferrable_ms_reduction_pct"] == pytest.approx(100 * (1 - 0.5 / 6.0))
    assert lazy["refresh_ops_reduction_pct"] == pytest.approx(80.0)
    assert lazy["refresh_ops_reduction_pct_incl_outstanding"] == pytest.approx(50.0)
    assert (lazy["rankings_changed"], lazy["top5_changed"], lazy["questions_compared"]) == (1, 1, 10)
    assert (lazy["fresh@5_gained"], lazy["fresh@5_lost"]) == (0, 0) and not lazy["fresh@5_tie_by_construction"]
    assert lazy["verdict@5_all_ms"] == "pass" and lazy["verdict@5_refresh_ops"] == "pass"
    assert lazy["verdict@5_all_ms_incl_outstanding"] == "fail"  # 30% is short of 40%
    assert lazy["verdict@5_refresh_ops_incl_outstanding"] == "pass"

    batched = h4["sf-R2"]
    assert batched["delta_fresh@5_points"] == pytest.approx(-12.5)
    assert batched["all_ms_reduction_pct"] == pytest.approx(70.0)
    assert batched["fresh@5_lost"] == 1 and batched["verdict@5_all_ms"] == "fail"  # cheaper, but over 2 points staler
    assert batched["verdict@20_all_ms"] == "pass"  # Freshness@20 is unchanged in this fixture

    control = h4["hy-R1"]
    assert control["policy_can_change_ranking"] is False and control["rankings_changed"] == 0
    assert (
        control["verdict@5_all_ms"].startswith("n/a") and "no deferred component" in control["verdict@20_refresh_ops"]
    )

    links = h4["bo-R1"]
    assert (links["rankings_changed"], links["top5_changed"], links["top20_changed"]) == (1, 0, 1)
    assert links["fresh@5_tie_by_construction"] and not links["fresh@20_tie_by_construction"]
    assert links["verdict@5_all_ms"] == "fail" and links["verdict@5_deferrable_ms"] == "pass"  # 10% vs 50% less work


def test_criterion_is_configurable(runs):
    relaxed = {h["run"]: h for h in stream_report.build_report(runs, tolerance=15.0, min_reduction=65.0)["h4"]}
    assert relaxed["sf-R2"]["verdict@5_all_ms"] == "pass" and relaxed["sf-R1"]["verdict@5_all_ms"] == "fail"


def test_seeds_pool_into_one_family(tmp_path):
    for seed, (delta_questions, work) in enumerate(((0, 4.0), (1, 5.0), (0, 6.0))):
        dataset = "synth_t" if seed == 0 else f"synth_t_s{seed}"
        eager = [1, 1, 1, 1, 0, 1, 0, 0]
        lazy = [1, 1, 1, 1 - delta_questions, 0, 1, 0, 0]
        make_run(tmp_path, "sf-R0", "p3", "R0", eager, 10.0, dataset=dataset)
        make_run(tmp_path, "sf-R1", "p3", "R1", lazy, work, dataset=dataset)
    report = stream_report.build_report(sorted(tmp_path.glob("*/*")))
    (pooled,) = report["h4_pooled"]
    assert pooled["family"] == "synth_t" and pooled["seeds"] == 3
    assert pooled["delta_fresh@5_points"] == pytest.approx(-12.5 / 3)
    assert pooled["all_ms_reduction_pct"] == pytest.approx(50.0)
    assert pooled["all_ms_reduction_pct_sd"] == pytest.approx(10.0)
    assert pooled["verdict@5_all_ms"] == "fail" and pooled["verdict@5_all_ms_per_seed"] == ["pass", "fail", "pass"]
    assert pooled["verdict@20_all_ms"] == "pass"  # no Freshness@20 loss on any seed, 50% less work on average


def test_index_health_and_scaling_tables(runs, tmp_path):
    make_run(tmp_path, "hy-R0", "p2", "R0", [1] * 8, 7.0, dataset="synth_big", components=(), n_base=1000)
    report = stream_report.build_report([*runs, tmp_path / "synth_big" / "hy-R0"])
    health = {h["run"]: h for h in report["index_health"]}
    assert health["de-hnsw"]["change_points"] == pytest.approx(-4.0) and health["de-hnsw"]["recall_min"] == 0.95
    assert health["de-hnsw-rb"]["change_points"] == pytest.approx(0.0) and health["de-hnsw-rb"]["ann_rebuilds"] == 2
    # ageing = recall of the never-rebuilt graph minus a freshly rebuilt one on the same notes (25 and 50 updates)
    aged = health["de-hnsw"]
    assert aged["fresh_build_reference"] == "dense R0 hnsw(rebuild=25) flag" and aged["fresh_checkpoints"] == 2
    assert aged["ageing_gap_points_mean"] == pytest.approx(-2.5) and aged["ageing_gap_points_worst"] == pytest.approx(
        -4.0
    )
    assert health["de-hnsw-rb"]["ageing_gap_points_mean"] is None  # the reference has no gap to itself
    assert [p["updates_fed"] for p in health["de-hnsw"]["points"]] == [0, 25, 50]

    hybrid = [s for s in report["scaling"] if s["label"] == "hybrid R0 flat flag"]
    assert [s["n_notes"] for s in hybrid] == [150, 1050]  # ordered by size within one plan
    assert (
        hybrid[0]["build_s"] == 3.0
        and hybrid[0]["build_s_excl_embedding"] == 1.0
        and hybrid[0]["full_rebuild_s"] == 4.0
    )
    assert all(s["label"].split()[1] == "R0" for s in report["scaling"])  # deferred runs are not scaling points


def test_markdown_and_cli_outputs(runs, tmp_path):
    unscored = make_run(tmp_path, "sf-unscored", "p3", "adaptive", [0] * 8, 2.0, scored=False)
    (tmp_path / "not_a_run").mkdir()
    out = tmp_path / "out" / "stream"
    stream_report.main(["--runs", *map(str, [*runs, unscored, tmp_path / "not_a_run"]), "--out", str(out)])
    saved = json.loads(out.with_name("stream.json").read_text())
    assert len(saved["runs"]) == 10 and saved["criterion"] == {
        "tolerance_points": 2.0,
        "min_reduction_pct": 40.0,
        "k": 5,
    }
    text = out.with_name("stream.md").read_text()
    for needle in (
        "## 2. H4",
        "| synth_t | summary_first R1 flat flag | +0.0 | +0.0 | 1 / 10 | 1 / 1 | 0 / 0 | 0 / 0 | 60.0 / 30.0 |",
        "fail / pass / pass †",  # bounded R1: top-5 identical to R0, so the F@5 tie is by construction
        "n/a: the plan has no deferred component",
        "| 25 | 0.9700 | 0.9800 |",
        "dense R0 hnsw(rebuild=25) flag",
        "Runs without `freshness.json`",
        "sf-unscored",
    ):
        assert needle in text, needle
    with pytest.raises(ValueError, match="no stream run found"):
        stream_report.build_report([tmp_path / "not_a_run"])


def test_combo_specs_and_presets():
    combo = stream_matrix.parse_combo("plan=bounded, policy=R2, batch=500, ann=hnsw, rebuild_every=2000, version=hide")
    assert combo.name == "bounded-R2-b500-hnsw-rb2000-hide"
    assert stream_matrix.parse_combo("plan=p2").name == "hybrid-R0-flat-flag"
    for bad in ("policy=R1", "plan=hybrid,policy=R9", "plan=nope", "plan=hybrid,speed=fast", "plan=hybrid,ann=ivf"):
        with pytest.raises(ValueError):
            stream_matrix.parse_combo(bad)
    names = [c.name for c in stream_matrix.resolve(["h4", "version", "h5"], ["plan=hybrid"], n_updates=4000)]
    assert len(names) == len(set(names)) and names[0] == "hybrid-R0-flat-flag"  # the live-embedding run comes first
    assert "dense-R0-hnsw-rb800-flag" in names and "summary_first-R2-b1000-flat-flag" in names
    assert {"hybrid-R0-flat-hide", "hybrid-R0-flat-chase", "bounded-adaptive-b100-flat-flag"} <= set(names)


def test_matrix_runs_scores_and_reports_in_one_process(tmp_path):
    generate(SynthConfig(name="t600", n_notes=600, n_questions=12, n_stream_questions=40), tmp_path / "data")
    dataset, runs_dir = tmp_path / "data" / "t600", tmp_path / "runs"
    args = ["--dataset", str(dataset), "--runs-dir", str(runs_dir), "--encoder", "stub", "--matrix", "test"]
    run_dirs = stream_matrix.main([*args, "--combo", "plan=bm25", "--measure-rebuild"])
    assert len(run_dirs) == 9 and all((d / "freshness.json").exists() for d in run_dirs)
    live = [json.loads((d / "maintenance.json").read_text())["embedding"]["updates_live"] for d in run_dirs]
    assert live[0] > 0 and not any(live[1:])  # notes are embedded once, by the first combination
    report = json.loads((runs_dir / "stream_report.json").read_text())
    assert len(report["runs"]) == 9 and report["exposure"][0]["dataset"] == "t600"
    compared = {h["label"] for h in report["h4"]}
    assert {"summary_first R1 flat flag", "bounded R1 flat flag", "bounded R2(b=50) flat flag"} == compared
    assert len(report["index_health"]) == 1 and report["index_health"][0]["ann_rebuilds"] >= 1
    assert "stub encoder" in (runs_dir / "stream_report.md").read_text()

    before = (run_dirs[0] / "maintenance.json").stat().st_mtime_ns
    stream_matrix.main([*args, "--resume", "--no-score"])
    assert (run_dirs[0] / "maintenance.json").stat().st_mtime_ns == before  # finished combinations are not redone
