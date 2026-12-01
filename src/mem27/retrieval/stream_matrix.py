"""Several plan x policy x index combinations over one update stream, in a single process.

Each fresh Python process costs minutes of start-up on the cluster and reloads the embedding model, so this
driver loads the encoder once, embeds every note once (the first dense combination computes the embeddings
live, one update note at a time, and so measures the per-update embedding cost; later combinations reuse them
from the cache and charge that measured cost), then scores freshness and writes the report tables. Every
combination is the same code path as `scripts/maintenance_stream.py` (`stream.run_one`).

Combinations come from presets (`--matrix`) and/or explicit `--combo` specs:

  h4       hybrid R0 and R1 (control: no deferred component), summary_first and bounded under R0, R1, R2
           (batch 100 and 1000) and adaptive
  h4_core  h4 without R2 batch 1000 and adaptive (for repeat seeds of a large dataset)
  version  hybrid R0 with version policy flag, hide and chase
  h5       dense on the exact index, and on HNSW with eager commits (never rebuilt / rebuilt from scratch every
           second health checkpoint) and with batched commits
  scaling  the R0 run of hybrid, dense-HNSW, summary_first and bounded (for dataset sizes run only for scaling)
  one_hop  one_hop under R0 and R1 (same link component as bounded; optional)
  test     a small cross-section for the CPU pre-test

  --combo plan=bounded,policy=R2,batch=500,ann=hnsw,rebuild_every=2000,version=hide

  python scripts/stream_matrix.py --dataset data/synth_10k --matrix h4 version h5 \\
      --report-out docs/final/stream_synth_10k
"""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter

import yaml

from mem27.retrieval import stream, stream_report
from mem27.retrieval.encoder import make_encoder
from mem27.retrieval.maintained import VERSION_POLICIES
from mem27.retrieval.plans import plan_id, plan_name

POLICIES = ("R0", "R1", "R2", "adaptive")
DEFAULT_BATCH = 100


@dataclass(frozen=True)
class Combo:
    plan: str
    policy: str = "R0"
    batch: int = DEFAULT_BATCH
    ann: str = "flat"
    rebuild_every: int = 0
    version: str = "flag"

    def __post_init__(self) -> None:
        plan_id(self.plan)  # raises on an unknown plan
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; expected one of {', '.join(POLICIES)}")
        if self.ann not in ("flat", "hnsw"):
            raise ValueError(f"unknown ann {self.ann!r}; expected flat or hnsw")
        if self.version not in VERSION_POLICIES:
            raise ValueError(f"unknown version policy {self.version!r}; expected one of {', '.join(VERSION_POLICIES)}")
        if self.batch < 1 or self.rebuild_every < 0:
            raise ValueError("batch must be at least 1 and rebuild_every at least 0")

    @property
    def name(self) -> str:
        """Run directory name; the batch size shows only where it matters (R2, or adaptive's batched ANN)."""
        policy = self.policy + (f"-b{self.batch}" if self.policy in ("R2", "adaptive") else "")
        ann = self.ann + (f"-rb{self.rebuild_every}" if self.ann == "hnsw" else "")
        return f"{plan_name(self.plan)}-{policy}-{ann}-{self.version}"


def parse_combo(spec: str) -> Combo:
    """`plan=hybrid,policy=R1,ann=hnsw,rebuild_every=1000,version=hide,batch=100` (only plan is required)."""
    fields: dict[str, str] = {}
    for part in spec.split(","):
        key, sep, value = part.partition("=")
        if not sep or key.strip() not in ("plan", "policy", "batch", "ann", "rebuild_every", "version"):
            raise ValueError(f"bad --combo part {part!r} in {spec!r}; use key=value with plan, policy, batch, ann, ...")
        fields[key.strip()] = value.strip()
    if "plan" not in fields:
        raise ValueError(f"--combo {spec!r} names no plan")
    return Combo(
        plan=fields["plan"],
        policy=fields.get("policy", "R0"),
        batch=int(fields.get("batch", DEFAULT_BATCH)),
        ann=fields.get("ann", "flat"),
        rebuild_every=int(fields.get("rebuild_every", 0)),
        version=fields.get("version", "flag"),
    )


def preset(name: str, n_updates: int, health_points: int = 10) -> list[Combo]:
    """The combinations of one named preset.

    The HNSW rebuild period is two index-health intervals, so every second health checkpoint measures a graph
    that was just built from scratch: the reference the never-rebuilt graph is compared to at the same point.
    """
    period = 2 * max(1, n_updates // max(1, health_points))
    deferred = [("R0", DEFAULT_BATCH), ("R1", DEFAULT_BATCH), ("R2", DEFAULT_BATCH), ("R2", 1000)]
    deferred.append(("adaptive", DEFAULT_BATCH))
    if name == "h4":
        control = [Combo("hybrid"), Combo("hybrid", "R1")]  # R1 on a plan with nothing to defer: must change nothing
        return control + [Combo(plan, p, b) for plan in ("summary_first", "bounded") for p, b in deferred]
    if name == "h4_core":  # h4 without the large batch and the adaptive policy (cheaper repeat seeds)
        core = [("R0", DEFAULT_BATCH), ("R1", DEFAULT_BATCH), ("R2", DEFAULT_BATCH)]
        control = [Combo("hybrid"), Combo("hybrid", "R1")]
        return control + [Combo(plan, p, b) for plan in ("summary_first", "bounded") for p, b in core]
    if name == "version":
        return [Combo("hybrid", version=v) for v in VERSION_POLICIES]
    if name == "h5":
        return [
            Combo("dense"),
            Combo("dense", ann="hnsw"),
            Combo("dense", ann="hnsw", rebuild_every=period),
            Combo("dense", "R2", ann="hnsw"),
        ]
    if name == "scaling":
        return [Combo("hybrid"), Combo("dense", ann="hnsw"), Combo("summary_first"), Combo("bounded")]
    if name == "one_hop":
        return [Combo("one_hop"), Combo("one_hop", "R1")]
    if name == "test":
        return [
            Combo("hybrid"),
            Combo("summary_first"),
            Combo("summary_first", "R1"),
            Combo("bounded"),
            Combo("bounded", "R1"),
            Combo("bounded", "R2", 50),
            Combo("dense", ann="hnsw", rebuild_every=period),
            Combo("hybrid", version="hide"),
        ]
    raise ValueError(f"unknown matrix preset {name!r}; expected one of {', '.join(PRESETS)}")


PRESETS = ("h4", "h4_core", "version", "h5", "scaling", "one_hop", "test")


def resolve(matrix: list[str], combos: list[str], n_updates: int, health_points: int = 10) -> list[Combo]:
    """Presets then explicit combos, in that order and without repeats. Every preset starts with a dense plan
    that has no derived component, so the run that computes the embeddings live measures little else."""
    wanted: list[Combo] = []
    presets = [c for name in matrix for c in preset(name, n_updates, health_points)]
    for combo in presets + [parse_combo(spec) for spec in combos]:
        if combo not in wanted and all(combo.name != other.name for other in wanted):
            wanted.append(combo)
    return wanted


def _stamp(message: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def _finished(run_dir: Path, limit_updates: int | None) -> bool:
    path = run_dir / "maintenance.json"
    return path.exists() and json.loads(path.read_text()).get("limit_updates") == limit_updates


def main(argv: list[str] | None = None) -> list[Path]:
    parser = argparse.ArgumentParser(description="Run a matrix of stream combinations in one process.")
    parser.add_argument("--dataset", required=True, help="directory with notes.jsonl, updates.jsonl and questions")
    parser.add_argument("--matrix", nargs="*", default=[], choices=PRESETS, help="named sets of combinations")
    parser.add_argument("--combo", action="append", default=[], help="plan=...,policy=...,ann=...,... (repeatable)")
    parser.add_argument("--runs-dir", default=None, help="parent of the run directories (default runs/stream-<ds>)")
    parser.add_argument("--emb-cache", default=None, help=".npz embedding cache (default <runs-dir>/embeddings.npz)")
    parser.add_argument("--questions-file", default="questions_stream.jsonl")
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--health-points", type=int, default=10, help="hnsw: index-health checks over the stream")
    parser.add_argument("--limit-updates", type=int, default=None, help="feed only the first N updates (tests)")
    parser.add_argument("--measure-rebuild", action="store_true", help="time a full rebuild after each R0 run")
    parser.add_argument("--resume", action="store_true", help="skip combinations whose run directory is complete")
    parser.add_argument("--no-score", action="store_true", help="do not run the freshness scorer and the report")
    parser.add_argument("--report-out", default=None, help="report prefix (default <runs-dir>/stream_report)")
    parser.add_argument("--list", action="store_true", help="print the resolved combinations and exit")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    dataset = Path(args.dataset)
    runs_dir = Path(args.runs_dir) if args.runs_dir else Path("runs") / f"stream-{dataset.name}"
    n_updates, _ = stream._limited_stream(dataset / "updates.jsonl", args.limit_updates)
    combos = resolve(args.matrix, args.combo, n_updates, args.health_points)
    if not combos:
        parser.error("nothing to run: pass --matrix and/or --combo")
    if args.list:
        for combo in combos:
            print(combo.name)
        return [runs_dir / combo.name for combo in combos]

    config = yaml.safe_load(Path(args.config).read_text())
    started = perf_counter()
    todo = [c for c in combos if not (args.resume and _finished(runs_dir / c.name, args.limit_updates))]
    encoder = None
    if any(plan_id(c.plan) != "p0" for c in todo):
        _stamp(f"loading encoder ({args.encoder})")
        encoder = make_encoder(args.encoder, config)
        _stamp(f"encoder ready: {encoder.name} on {getattr(encoder, 'device', 'cpu')}")
    cache_path = Path(args.emb_cache) if args.emb_cache else runs_dir / "embeddings.npz"
    cache = stream.open_cache(cache_path, encoder)
    if cache is not None and cache.vectors:
        _stamp(f"embedding cache {cache_path}: {len(cache.vectors)} notes, {cache.per_note_ms:.2f} ms per update note")

    _stamp(
        f"{len(combos)} combinations on {dataset.name} ({n_updates} updates), {len(combos) - len(todo)} already done"
    )
    for index, combo in enumerate(combos, start=1):
        out = runs_dir / combo.name
        if combo not in todo:
            _stamp(f"[{index}/{len(combos)}] {combo.name}: complete, skipped (--resume)")
            continue
        began = perf_counter()
        report = stream.run_one(
            encoder,
            config,
            dataset,
            out,
            plan=combo.plan,
            policy=combo.policy,
            batch_size=combo.batch,
            ann=combo.ann,
            rebuild_every=combo.rebuild_every,
            version_policy=combo.version,
            cache=cache,
            questions_file=args.questions_file,
            health_points=args.health_points,
            limit_updates=args.limit_updates,
            measure_rebuild=args.measure_rebuild and combo.policy == "R0",
            seed=args.seed,
            resolved_extra={"encoder_kind": args.encoder, "config_path": args.config, "emb_cache": str(cache_path)},
        )
        gc.collect()  # the finished store holds reference cycles; free it before the next one is built
        emb = report["embedding"]
        _stamp(
            f"[{index}/{len(combos)}] {combo.name}: {perf_counter() - began:.0f} s, "
            f"build {report['build_ms'] / 1000:.1f} s, "
            f"{report['work_ms_per_update']:.3f} ms work/update, p95 retrieval "
            f"{report['retrieval_latency_ms']['p95']:.1f} ms, {report['n_questions']} questions, "
            f"embeddings live/cached {emb['updates_live']}/{emb['updates_cached']}"
        )

    run_dirs = [runs_dir / combo.name for combo in combos]
    if not args.no_score:
        from mem27.eval import freshness  # the scorer: read-only use of the shared evaluation code

        _stamp("scoring freshness")
        freshness.main(["--run", *map(str, run_dirs), "--data", str(dataset), "--questions", args.questions_file])
        report_out = args.report_out or str(runs_dir / "stream_report")
        stream_report.main(
            [
                "--runs",
                *map(str, run_dirs),
                "--data",
                str(dataset),
                "--questions-file",
                args.questions_file,
                "--out",
                report_out,
            ]
        )
    _stamp(f"stream matrix finished in {perf_counter() - started:.0f} s")
    return run_dirs
