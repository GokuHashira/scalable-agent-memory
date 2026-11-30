"""The whole reader-free pipeline for one dataset in a single process.

Build every index component, run the six plans, write the recall table, and score the encoder-skipping cascades.
It calls the same entry points as the separate CLIs (`build_indexes.py`, `run_plan.py`, `evaluate.py`,
`skip_cascade.py`) with the same arguments, so the outputs are identical; the only difference is that the
interpreter starts once and the embedding model is loaded once. On the cluster each fresh Python process spends
minutes importing torch and loading the model from scratch storage, which is expensive on a GPU node.

  python scripts/run_dataset.py --dataset data/locomo --out-prefix docs/final
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

from mem27.retrieval import indexing, runner, skip_cascade
from mem27.retrieval.encoder import Encoder, make_encoder
from mem27.retrieval.metrics import write_reports
from mem27.retrieval.plans import PLAN_NAMES

COMPONENTS = "bm25,dense,summary_first,links"


def _share_encoder() -> None:
    """Makes the build and every plan run reuse one encoder instance per (kind, model) instead of reloading it."""
    cache: dict[tuple[str, str], Encoder] = {}

    def cached(kind: str, config: dict[str, Any]) -> Encoder:
        key = (kind, config["encoder"]["model"])
        if key not in cache:
            cache[key] = make_encoder(kind, config)
        return cache[key]

    indexing.make_encoder = cached  # type: ignore[assignment]
    runner.make_encoder = cached  # type: ignore[assignment]


def _stamp(message: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build, run the six plans, evaluate and score cascades.")
    parser.add_argument("--dataset", required=True, help="dir with notes.jsonl and questions.jsonl")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--runs-dir", default="runs", help="run directories are <runs-dir>/<plan>-<ds>-seed0-warm")
    parser.add_argument("--out-prefix", default="docs/final", help="directory for the recall and cascade tables")
    parser.add_argument("--split-from", default=None, help="questions.jsonl with the dev/test split for cascades")
    parser.add_argument("--skip-build", action="store_true", help="reuse the indexes already in <dataset>/index")
    args = parser.parse_args(argv)
    dataset, runs_dir, out = Path(args.dataset), Path(args.runs_dir), Path(args.out_prefix)
    questions = str(dataset / "questions.jsonl")
    _share_encoder()
    if not args.skip_build:
        _stamp("build start")
        indexing.main(
            ["--dataset", str(dataset), "--plans", COMPONENTS, "--encoder", args.encoder, "--config", args.config]
        )
    run_dirs = []
    for plan in PLAN_NAMES.values():
        _stamp(f"run {plan}")
        run_dir = runs_dir / f"{plan}-{dataset.name}-seed0-warm"
        runner.main(
            [
                "--plan",
                plan,
                "--dataset",
                str(dataset),
                "--encoder",
                args.encoder,
                "--config",
                args.config,
                "--seed",
                "0",
                "--cache",
                "warm",
                "--out",
                str(run_dir),
            ]  # fmt: skip
        )
        run_dirs.append(run_dir)
    _stamp("evaluate")
    table = out / f"retrieval_table_{dataset.name}.md"
    write_reports(run_dirs, Path(questions), table)
    print(table.read_text())
    for full in ("dense", "hybrid"):
        cascade_args = [
            "--cheap", str(runs_dir / f"bm25-{dataset.name}-seed0-warm"),
            "--full", str(runs_dir / f"{full}-{dataset.name}-seed0-warm"),
            "--questions", questions, "--out", str(out / f"skip_cascade_{dataset.name}_{full}"),
        ]  # fmt: skip
        if args.split_from:
            cascade_args += ["--split-from", args.split_from]
        skip_cascade.main(cascade_args)
    _stamp("dataset pipeline finished OK")
