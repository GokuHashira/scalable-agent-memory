"""The CPU demo runs end to end in-process: bundles for every plan and memory system, recall in [0, 1], and a
summary that names every run."""

import importlib.util
from pathlib import Path

from mem27.schema import read_jsonl

ROOT = Path(__file__).resolve().parents[1]


def _demo():
    spec = importlib.util.spec_from_file_location("mem27_demo", ROOT / "scripts" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_demo_runs_every_plan_and_scores_it(tmp_path):
    demo = _demo()
    result = demo.main(["--out", str(tmp_path / "demo"), "--questions", "4"])
    names = (*demo.PLANS, *demo.MEMORY)
    assert set(result["table"]) == set(names)
    for name in names:
        bundles = list(read_jsonl(result["runs"] / name / "bundles.jsonl"))
        assert len(bundles) == 4 and all(b["total_tokens"] <= 2048 for b in bundles)
        # bm25 may return nothing for the abstention question (none of its words occur); others always have evidence
        assert all(b["note_ids"] for b in bundles if not b["question_id"].endswith("_abs"))
        row = result["table"][name]
        for metric in ("session_recall@5", "session_recall@20", "turn_recall@20"):
            assert 0.0 <= row[metric] <= 1.0
        assert name in result["summary"]
    assert result["allmem"]["per_turn"]["llm_calls_per_turn"] > 0  # the stand-in writer was called and counted
    assert (tmp_path / "demo" / "summary.txt").read_text().strip() == result["summary"].strip()

    again = demo.main(["--out", str(tmp_path / "demo"), "--questions", "4"])  # re-run into the same directory
    assert {n: r["turn_recall@20"] for n, r in again["table"].items()} == {
        n: r["turn_recall@20"] for n, r in result["table"].items()
    }
