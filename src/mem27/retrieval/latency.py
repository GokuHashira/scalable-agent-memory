"""Cold vs warm and concurrency 1 vs 3 retrieval latency, per plan, from the persisted indexes.

Protocol. One fresh Python process per (plan, repetition); repetitions are interleaved over the plans so that
drift in node load does not line up with a plan. Inside a process, in this order:

  1. load the embedder (and the cross-encoder for hybrid_rerank), timed apart from everything else;
  2. load the persisted indexes of every history the question sample touches (timed, not part of any latency);
  3. COLD pass: the N sampled questions once, one after another on the main thread, with no warm-up query of any
     kind. The first query is reported on its own (it carries the first model forward pass, on a GPU the first
     CUDA kernels, and the first tokenizer use); the pass percentiles show how fast that cost fades;
  4. `warmup_queries` (20) throwaway queries;
  5. WARM pass: the same N questions again, same code path as the cold pass;
  6. concurrency 1, then concurrency 3: closed-loop client threads that take the next question as soon as their
     previous one returned, all against the same loaded retrievers. Per-query latency is measured inside the
     client thread; throughput is questions / wall time of the whole pass.

What "cold" does not mean: the operating system's page cache cannot be dropped without root, so the files may
or may not be in memory when a process starts (the share of index and model bytes resident before loading is
recorded, best effort); and because index load is finished before the cold pass, the cold numbers contain no
disk read of an index.

Python threads share the interpreter lock, so three clients are not three times the work in parallel. The
report states the measured throughput ratio c=3 / c=1 and the CPU seconds used per wall second.

  python scripts/latency_run.py --dataset data/locomo --n-questions 200 --repetitions 3
"""

from __future__ import annotations

import argparse
import ctypes
import json
import mmap
import os
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from time import perf_counter, process_time
from typing import Any

import numpy as np
import yaml

from mem27.retrieval.base import BaseRetriever
from mem27.retrieval.controls import CONTROL_IDS, CONTROL_NAMES, Reranker, make_control, make_reranker
from mem27.retrieval.encoder import Encoder, make_encoder
from mem27.retrieval.hybrid import HybridRetriever
from mem27.retrieval.indexing import group_by_history
from mem27.retrieval.plans import PLAN_NAMES, load_plan, plan_id
from mem27.retrieval.profiling import capture_env
from mem27.retrieval.runner import _request
from mem27.schema import Question, RetrievalRequest, load_notes, load_questions

_CONTROL_BY_NAME = {name: key for key, name in CONTROL_NAMES.items()}
ALL_PLANS = [*PLAN_NAMES.values(), *CONTROL_NAMES.values()]
EXTRA_LIBS = ("transformers", "tokenizers", "huggingface-hub", "pyyaml")
STAGE_GROUPS = ("embed_query", "search", "rerank", "pack", "other")
THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_WAIT_POLICY",
    "TOKENIZERS_PARALLELISM",
)
_BORROWED = "Already borrowed"  # HF fast tokenizers raise this when two threads reconfigure one tokenizer


def select_questions(questions: list[Question], n: int | None) -> list[Question]:
    """`n` questions evenly spaced over the file (so every history of a multi-history file is hit); all if None."""
    if n is None or n >= len(questions):
        return list(questions)
    return [questions[(i * len(questions)) // n] for i in range(n)]


def summarise(values: Iterable[float]) -> dict[str, float]:
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return {"n": 0}
    return {
        "n": int(array.size),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "mean": float(array.mean()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def group_stages(total_ms: float, stages: dict[str, float]) -> dict[str, float]:
    """Folds a bundle's stage timers into query embedding, index search, reranking, packing and the rest.

    `search` is every other index-side stage (bm25, dense, fuse, expand, rank, mmr). `rerank` is the stage of
    that name: the cross-encoder in hybrid_rerank, and in one_hop and bounded the cosine re-ranking of the
    expanded turns (no model call). `other` is the time inside retrieve() that no stage timer covers.
    """
    grouped = dict.fromkeys(STAGE_GROUPS, 0.0)
    for name, ms in stages.items():
        if name.endswith("encode_query"):
            grouped["embed_query"] += ms
        elif name in ("pack", "rerank"):
            grouped[name] += ms
        else:
            grouped["search"] += ms
    grouped["other"] = max(0.0, total_ms - sum(stages.values()))
    return grouped


def resident_fraction(paths: Iterable[Path]) -> dict[str, Any] | None:
    """Share of the files' bytes already in the OS page cache (mincore), without reading them. Best effort:

    None when the platform or the file system does not answer. A network file system with its own client cache
    may report 0 here although reads are served from memory.
    """
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        page = mmap.PAGESIZE
        pages = resident = size_total = 0
        for path in paths:
            size = path.stat().st_size
            if size == 0:
                continue
            with path.open("rb") as handle, mmap.mmap(handle.fileno(), size, access=mmap.ACCESS_COPY) as mapped:
                count = (size + page - 1) // page
                vector = (ctypes.c_ubyte * count)()
                anchor = ctypes.c_char.from_buffer(mapped)
                try:
                    if libc.mincore(ctypes.c_void_p(ctypes.addressof(anchor)), ctypes.c_size_t(size), vector) != 0:
                        return None
                finally:
                    del anchor
                pages += count
                resident += sum(byte & 1 for byte in vector)
                size_total += size
        return {"bytes": size_total, "resident_fraction": resident / pages if pages else None}
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _model_files(model: str) -> list[Path]:
    hub = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
    return sorted((hub / f"models--{model.replace('/', '--')}" / "snapshots").glob("*/*.safetensors"))


def node_load() -> dict[str, Any]:
    """How busy the node is right now: load averages and, on a GPU node, utilisation and the compute processes."""
    load: dict[str, Any] = {"loadavg": list(os.getloadavg())}
    if shutil.which("nvidia-smi") is None:
        return load
    for key, query in (
        ("gpus", "--query-gpu=index,name,utilization.gpu,memory.used"),
        ("gpu_processes", "--query-compute-apps=pid,used_memory"),
    ):
        try:
            out = subprocess.run(
                ["nvidia-smi", query, "--format=csv,noheader"], capture_output=True, text=True, timeout=20, check=True
            )
            load[key] = [line.strip() for line in out.stdout.splitlines() if line.strip()]
        except (subprocess.SubprocessError, OSError) as exc:
            load[key] = f"nvidia-smi failed: {exc}"
    return load


def runtime_info(encoder: Encoder | None) -> dict[str, Any]:
    """Thread pools, CPU affinity and (when torch is already loaded) the device facts of this process."""
    import faiss

    info: dict[str, Any] = {
        "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
        "faiss_threads": faiss.omp_get_max_threads(),
        "faiss": getattr(faiss, "__version__", None),
        "thread_env": {var: os.environ.get(var) for var in THREAD_VARS},
        "encoder": encoder.name if encoder is not None else None,
        "encoder_device": getattr(encoder, "device", "cpu") if encoder is not None else None,
    }
    torch = sys.modules.get("torch")
    if torch is not None:
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["cuda"] = torch.version.cuda
        if info["cuda_available"]:
            info["cuda_device"] = torch.cuda.get_device_name(0)
            info["cudnn"] = torch.backends.cudnn.version()
    return info


def _stamp(message: str) -> None:
    """Progress line of a worker process (stderr, so a stalled phase can be seen in the job log)."""
    print(f"{datetime.now():%H:%M:%S} [latency] {message}", file=sys.stderr, flush=True)


def _retrieve(retriever: BaseRetriever, request: RetrievalRequest) -> tuple[float, dict[str, float], int]:
    """(wall ms, stage ms, tokenizer-contention retries). A retried query keeps the time its retries cost."""
    began = perf_counter()
    retries = 0
    while True:
        try:
            bundle = retriever.retrieve(request)
            break
        except RuntimeError as exc:
            if _BORROWED not in str(exc) or retries >= 100:
                raise
            retries += 1
    return (perf_counter() - began) * 1000.0, bundle.latency_ms["stages"], retries


Job = tuple[BaseRetriever, RetrievalRequest]


def run_pass(jobs: list[Job], clients: int | None = None) -> dict[str, Any]:
    """Runs every job once and returns its latencies in job order.

    `clients=None` runs on the calling thread (cold and warm passes). Otherwise `clients` threads start together
    and each takes the next unclaimed job until none is left (closed loop, no think time).
    """
    results: list[tuple[float, dict[str, float], int] | None] = [None] * len(jobs)
    errors: list[BaseException] = []
    cpu_began, began = process_time(), perf_counter()
    if clients is None:
        for position, (retriever, request) in enumerate(jobs):
            results[position] = _retrieve(retriever, request)
    else:
        lock, cursor, gate = threading.Lock(), iter(range(len(jobs))), threading.Barrier(clients + 1)

        def client() -> None:
            gate.wait()
            while not errors:
                with lock:
                    position = next(cursor, None)
                if position is None:
                    return
                try:
                    results[position] = _retrieve(*jobs[position])
                except BaseException as exc:  # noqa: BLE001 - reported by the caller's thread below
                    errors.append(exc)

        threads = [threading.Thread(target=client, daemon=True) for _ in range(clients)]
        for thread in threads:
            thread.start()
        gate.wait()
        cpu_began, began = process_time(), perf_counter()
        for thread in threads:
            thread.join()
    wall_s, cpu_s = perf_counter() - began, process_time() - cpu_began
    if errors:
        raise errors[0]
    done = [r for r in results if r is not None]
    grouped = [group_stages(ms, stages) for ms, stages, _ in done]
    return {
        "clients": clients or 1,
        "wall_s": wall_s,
        "cpu_s": cpu_s,
        "cpu_per_wall": cpu_s / wall_s if wall_s > 0 else None,
        "qps": len(done) / wall_s if wall_s > 0 else None,
        "tokenizer_retries": sum(r for _, _, r in done),
        "latency_ms": summarise(ms for ms, _, _ in done),
        "stage_group_p50_ms": {g: float(np.median([row[g] for row in grouped])) for g in STAGE_GROUPS},
        "stage_group_mean_ms": {g: float(np.mean([row[g] for row in grouped])) for g in STAGE_GROUPS},
        "raw_ms": [round(ms, 4) for ms, _, _ in done],
        "raw_stages_ms": [{k: round(v, 4) for k, v in stages.items()} for _, stages, _ in done],
    }


def _load_retriever(
    name: str,
    index_dir: Path,
    history: str,
    notes: list,
    encoder: Encoder | None,
    reranker: Reranker | None,
    config: dict[str, Any],
) -> BaseRetriever:
    if name not in _CONTROL_BY_NAME:
        return load_plan(name, index_dir, history, notes, encoder, config)
    hybrid = load_plan("p2", index_dir, history, notes, encoder, config)
    assert isinstance(hybrid, HybridRetriever)
    control = make_control(_CONTROL_BY_NAME[name], hybrid, reranker, config)
    control.build(notes, None)
    return control


def measure(
    name: str,
    dataset_dir: Path,
    index_dir: Path,
    config: dict[str, Any],
    encoder_kind: str = "model",
    reranker_kind: str = "model",
    n_questions: int | None = None,
    concurrency: tuple[int, ...] = (1, 3),
) -> dict[str, Any]:
    """One plan, one repetition, in the calling process. For an honest cold pass the process must be fresh."""
    if name not in ALL_PLANS:
        raise ValueError(f"unknown plan {name!r}; expected one of {', '.join(ALL_PLANS)}")
    request_plan = CONTROL_IDS[_CONTROL_BY_NAME[name]] if name in _CONTROL_BY_NAME else plan_id(name)
    load_at_start = node_load()
    process: dict[str, Any] = {}
    encoder: Encoder | None = None
    reranker: Reranker | None = None
    needs_encoder, needs_reranker = name != "bm25", name == CONTROL_NAMES["rerank"]

    cache: dict[str, Any] = {}
    if needs_encoder and encoder_kind == "model":
        cache["encoder_weights"] = resident_fraction(_model_files(config["encoder"]["model"]))
        began = perf_counter()
        import sentence_transformers  # noqa: F401  # ty: ignore[unresolved-import]
        import torch  # noqa: F401  # ty: ignore[unresolved-import]

        process["import_torch_ms"] = (perf_counter() - began) * 1000.0
        _stamp(f"{name}: torch imported in {process['import_torch_ms'] / 1000:.1f} s")
    if needs_encoder:
        began = perf_counter()
        encoder = make_encoder(encoder_kind, config)
        process["encoder_load_ms"] = (perf_counter() - began) * 1000.0
    if needs_reranker:
        began = perf_counter()
        reranker = make_reranker(reranker_kind, config)
        process["reranker_load_ms"] = (perf_counter() - began) * 1000.0

    began = perf_counter()
    questions = select_questions(load_questions(dataset_dir / "questions.jsonl"), n_questions)
    notes_by_history = group_by_history(load_notes(dataset_dir / "notes.jsonl"))
    process["data_load_ms"] = (perf_counter() - began) * 1000.0
    histories = sorted({q.history_id for q in questions})
    index_files = [p for h in histories for p in (index_dir / h).rglob("*") if p.is_file()]
    cache["index_files"] = resident_fraction(index_files)
    retrievers: dict[str, BaseRetriever] = {}
    per_history_ms = []
    for history in histories:
        began = perf_counter()
        retrievers[history] = _load_retriever(
            name, index_dir, history, notes_by_history[history], encoder, reranker, config
        )
        per_history_ms.append((perf_counter() - began) * 1000.0)
    process["index_load_ms"] = float(sum(per_history_ms))
    process["index_load_per_history_ms"] = summarise(per_history_ms)
    process["page_cache_before_load"] = cache
    _stamp(f"{name}: models and {len(histories)} history indexes loaded; cold pass over {len(questions)} questions")

    jobs: list[Job] = [(retrievers[q.history_id], _request(q, request_plan, config)) for q in questions]
    cold = run_pass(jobs)
    cold["first_query_ms"] = cold["raw_ms"][0]
    cold["first_query_stage_groups_ms"] = group_stages(cold["raw_ms"][0], cold["raw_stages_ms"][0])
    cold["after_first_query_ms"] = summarise(cold["raw_ms"][1:])
    n_warmup = config["warmup_queries"]
    _stamp(f"{name}: cold pass {cold['wall_s']:.1f} s; {n_warmup} warm-up queries, then the warm pass")
    run_pass([jobs[i % len(jobs)] for i in range(n_warmup)])
    warm = run_pass(jobs)
    by_clients: dict[str, Any] = {}
    for clients in concurrency:
        _stamp(f"{name}: pass with {clients} client thread(s)")
        by_clients[str(clients)] = run_pass(jobs, clients=clients)
    _stamp(f"{name}: done")
    result: dict[str, Any] = {
        "plan": name,
        "plan_id": request_plan,
        "dataset": str(dataset_dir),
        "n_questions": len(questions),
        "n_histories": len(histories),
        "warmup_queries": n_warmup,
        "encoder_kind": encoder_kind,
        "reranker": reranker.name if reranker is not None else None,
        "process": process,
        "runtime": runtime_info(encoder),
        "node_load_start": load_at_start,
        "node_load_end": node_load(),
        "cold": cold,
        "warm": warm,
        "concurrency": by_clients,
    }
    low, high = str(min(concurrency)), str(max(concurrency))
    if low != high and by_clients[low]["qps"]:
        result["throughput_ratio"] = {
            "clients": [int(high), int(low)],
            "value": by_clients[high]["qps"] / by_clients[low]["qps"],
        }
    return result


def _metric_values(rep: dict[str, Any], low: str, high: str) -> dict[str, float | None]:
    process, cold, warm, conc = rep["process"], rep["cold"], rep["warm"], rep["concurrency"]
    flat: dict[str, float | None] = {
        "process_wall_s": rep.get("process_wall_s"),
        "import_torch_ms": process.get("import_torch_ms"),
        "encoder_load_ms": process.get("encoder_load_ms"),
        "reranker_load_ms": process.get("reranker_load_ms"),
        "index_load_ms": process["index_load_ms"],
        "cold_first_ms": cold["first_query_ms"],
        "cold_p50_ms": cold["latency_ms"]["p50"],
        "cold_p95_ms": cold["latency_ms"]["p95"],
        "cold_mean_ms": cold["latency_ms"]["mean"],
        "warm_p50_ms": warm["latency_ms"]["p50"],
        "warm_p95_ms": warm["latency_ms"]["p95"],
        "warm_mean_ms": warm["latency_ms"]["mean"],
        "throughput_ratio": rep.get("throughput_ratio", {}).get("value"),
    }
    for label, key in (("c_low", low), ("c_high", high)):
        flat[f"{label}_p50_ms"] = conc[key]["latency_ms"]["p50"]
        flat[f"{label}_p95_ms"] = conc[key]["latency_ms"]["p95"]
        flat[f"{label}_qps"] = conc[key]["qps"]
        flat[f"{label}_cpu_per_wall"] = conc[key]["cpu_per_wall"]
    for group in STAGE_GROUPS:
        flat[f"cold_first_{group}_ms"] = cold["first_query_stage_groups_ms"][group]
        flat[f"warm_{group}_p50_ms"] = warm["stage_group_p50_ms"][group]
    return flat


def across(values: list[float | None]) -> dict[str, Any] | None:
    """Median and inter-quartile range over repetitions (linear interpolation; with 3 values q1 and q3 are the
    midpoints between the median and the extremes)."""
    kept = [v for v in values if v is not None]
    if not kept:
        return None
    q1, median, q3 = (float(x) for x in np.percentile(kept, [25, 50, 75]))
    return {"median": median, "q1": q1, "q3": q3, "min": float(min(kept)), "max": float(max(kept)), "values": kept}


def aggregate(reps_by_plan: dict[str, list[dict[str, Any]]], concurrency: tuple[int, ...]) -> dict[str, Any]:
    low, high = str(min(concurrency)), str(max(concurrency))
    summary: dict[str, Any] = {}
    for name, reps in reps_by_plan.items():
        if not reps:
            continue
        rows = [_metric_values(rep, low, high) for rep in reps]
        summary[name] = {metric: across([row[metric] for row in rows]) for metric in rows[0]}
        summary[name]["tokenizer_retries"] = sum(
            p["tokenizer_retries"] for rep in reps for p in rep["concurrency"].values()
        )
    return summary


def _cell(stat: dict[str, Any] | None, digits: int = 1, spread: bool = False) -> str:
    if stat is None:
        return "-"
    if spread:
        return f"{stat['q1']:.{digits}f}–{stat['q3']:.{digits}f}"
    return f"{stat['median']:.{digits}f}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
        *("| " + " | ".join(r) + " |" for r in rows),
        "",
    ]


def render_markdown(report: dict[str, Any]) -> str:
    summary, meta, env = report["summary"], report["meta"], report["env"]
    low, high = min(meta["concurrency"]), max(meta["concurrency"])
    runtime = meta.get("runtime") or {}
    lines = [
        f"# Retrieval latency: cold vs warm, concurrency {low} vs {high} ({Path(meta['dataset']).name})",
        "",
        f"- Questions per pass: {meta['n_questions']} (evenly spaced over the question file, "
        f"{meta['n_histories']} histories); repetitions: {meta['repetitions']}; "
        f"isolation: {meta['isolation']}; warm-up queries: {meta['warmup_queries']}.",
        f"- Host {env['host']} (Slurm job {env['slurm_job_id']}), {env['cpu_model']}, "
        f"{runtime.get('affinity_cpus')} CPUs usable by the process, GPU: {env['gpu'] or 'none'}.",
        f"- Embedder {runtime.get('encoder')} on {runtime.get('encoder_device')}"
        f"{' (' + str(runtime['cuda_device']) + ')' if runtime.get('cuda_device') else ''}; "
        f"torch threads {runtime.get('torch_threads')}, faiss threads {runtime.get('faiss_threads')}, "
        f"thread environment {runtime.get('thread_env')}.",
        f"- Libraries: {env['libs']}; extra: {env.get('extra_libs')}; CUDA {runtime.get('cuda')}.",
        f"- Node exclusive: {meta.get('exclusive_note') or 'not stated by the job script'}.",
        "",
        "Every cell is the median over the repetitions of the per-repetition value; the second table gives the "
        "inter-quartile range (q1–q3) of the same cells. Latency is wall time of one `retrieve()` call in ms, "
        "reader excluded.",
        "",
        "## Latency (median over repetitions)",
        "",
    ]
    head = [
        "plan", "cold first", "cold p50", "cold p95", "warm p50", "warm p95",
        f"c={low} p50", f"c={low} p95", f"c={low} q/s", f"c={high} p50", f"c={high} p95", f"c={high} q/s",
        f"q/s ratio c{high}/c{low}", f"CPU s per wall s at c={high}",
    ]  # fmt: skip
    columns = [
        ("cold_first_ms", 1), ("cold_p50_ms", 2), ("cold_p95_ms", 2), ("warm_p50_ms", 2), ("warm_p95_ms", 2),
        ("c_low_p50_ms", 2), ("c_low_p95_ms", 2), ("c_low_qps", 1), ("c_high_p50_ms", 2), ("c_high_p95_ms", 2),
        ("c_high_qps", 1), ("throughput_ratio", 2), ("c_high_cpu_per_wall", 2),
    ]  # fmt: skip
    for title, spread in (("", False), ("## Inter-quartile range over repetitions (q1–q3)", True)):
        if title:
            lines += [title, ""]
        rows = [[name, *(_cell(stats[m], d, spread) for m, d in columns)] for name, stats in summary.items()]
        lines += _table(head, rows)
    lines += [
        "## Process start (not part of any latency above)",
        "",
        "Median over repetitions, seconds. `process` is the whole worker process as seen from outside "
        "(interpreter start, imports, loads, all passes).",
        "",
    ]
    start_cols = ["import_torch_ms", "encoder_load_ms", "reranker_load_ms", "index_load_ms"]
    rows = [
        [name, *(_cell(_scaled(stats[m], 0.001), 2) for m in start_cols), _cell(stats["process_wall_s"], 1)]
        for name, stats in summary.items()
    ]
    lines += _table(["plan", "import torch", "embedder load", "reranker load", "index load", "process"], rows)
    loads = sorted(
        (rep["process_order"], name, rep["process"])
        for name, reps in report["repetitions"].items()
        for rep in reps
        if "encoder_load_ms" in rep["process"]
    )
    lines += [
        "Import torch + embedder load in the order the processes ran, seconds (the first one reads the files in "
        "whatever cache state the node had): "
        + ", ".join(f"{(p.get('import_torch_ms', 0.0) + p['encoder_load_ms']) / 1000:.1f} ({n})" for _, n, p in loads)
        + ".",
        f"Share of bytes in the OS page cache before loading, first such process (mincore; a network file "
        f"system with its own cache reports 0): {loads[0][2]['page_cache_before_load'] if loads else 'n/a'}.",
        "",
        "## Where the time goes (ms; median over repetitions)",
        "",
    ]
    rows = []
    for name, stats in summary.items():
        rows.append([f"{name}, cold first query", *(_cell(stats[f"cold_first_{g}_ms"], 2) for g in STAGE_GROUPS)])
        rows.append([f"{name}, warm p50", *(_cell(stats[f"warm_{g}_p50_ms"], 2) for g in STAGE_GROUPS)])
    lines += _table(["plan, pass", "query embedding", "index search", "re-rank", "packing", "untimed rest"], rows)
    retries = sum(stats["tokenizer_retries"] for stats in summary.values())
    lines += [
        "`re-rank` is the cross-encoder for hybrid_rerank; for one_hop and bounded it is the cosine re-ranking of "
        "the expanded turns (no model call). MMR selection counts as index search.",
        "",
        "## What these numbers mean",
        "",
        "- **Cold** = the first pass over the questions in a fresh process, after the embedder and the indexes "
        "were loaded, with no warm-up query. Model load and index load are reported above, not inside it. "
        "`cold first` is the very first query; cold p50/p95 are over the whole first pass.",
        "- **Not cold:** the OS page cache (it cannot be dropped without root; the first process of a job reads "
        "model and index files in whatever state the node had, later processes most likely from memory), and "
        "the index data itself, which is in RAM before the first query.",
        f"- **Warm** = the same questions again in the same process after {meta['warmup_queries']} extra queries.",
        f"- **Concurrency** = closed-loop client threads in one Python process sharing the loaded retrievers; "
        f"c={low} and c={high} both run after the warm pass. q/s = questions / wall time of the pass. "
        f"Threads share the interpreter lock, so the `q/s ratio` column (1.0 = no gain, {high}.0 = perfect "
        f"scaling) and the CPU seconds per wall second are the measure of real parallelism. "
        f"Tokenizer contention retries over all runs: {retries}.",
        f"- Failed (plan, repetition) processes: {meta['failures'] or 'none'}.",
        "",
        "## Node load",
        "",
        f"- start: {meta['node_load_start']}",
        f"- end: {meta['node_load_end']}",
        "",
    ]
    return "\n".join(lines)


def _scaled(stat: dict[str, Any] | None, factor: float) -> dict[str, Any] | None:
    if stat is None:
        return None
    return {k: (v * factor if isinstance(v, float) else v) for k, v in stat.items() if k != "values"}


def _worker_command(args: argparse.Namespace, name: str, out: Path) -> list[str]:
    command = [
        sys.executable, "-m", "mem27.retrieval.latency", "--worker", name, "--worker-out", str(out),
        "--dataset", args.dataset, "--config", args.config, "--encoder", args.encoder, "--reranker", args.reranker,
        "--concurrency", *map(str, args.concurrency),
    ]  # fmt: skip
    if args.index_dir:
        command += ["--index-dir", args.index_dir]
    if args.n_questions is not None:
        command += ["--n-questions", str(args.n_questions)]
    return command


def _measure_from_args(args: argparse.Namespace, name: str) -> dict[str, Any]:
    dataset = Path(args.dataset)
    return measure(
        name,
        dataset,
        Path(args.index_dir) if args.index_dir else dataset / "index",
        yaml.safe_load(Path(args.config).read_text()),
        args.encoder,
        args.reranker,
        args.n_questions,
        tuple(args.concurrency),
    )


def run(args: argparse.Namespace) -> Path:
    dataset = Path(args.dataset)
    out_dir = Path(args.out) if args.out else Path("runs") / f"latency-{dataset.name}"
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    load_start = node_load()
    reps_by_plan: dict[str, list[dict[str, Any]]] = {name: [] for name in args.plans}
    failures: list[str] = []
    order = 0
    for rep in range(args.repetitions):
        for name in args.plans:
            raw_path = raw_dir / f"{name}-rep{rep}.json"
            began = perf_counter()
            try:
                if args.in_process:
                    result = _measure_from_args(args, name)
                else:
                    raw_path.unlink(missing_ok=True)
                    subprocess.run(_worker_command(args, name, raw_path), check=True)
                    result = json.loads(raw_path.read_text())
            except (subprocess.CalledProcessError, OSError, ValueError, RuntimeError) as exc:
                failures.append(f"{name} rep{rep}: {type(exc).__name__}: {exc}")
                print(f"FAILED {failures[-1]}", flush=True)
                continue
            result.update(repetition=rep, process_order=order, process_wall_s=perf_counter() - began)
            order += 1
            raw_path.write_text(json.dumps(result))
            reps_by_plan[name].append(result)
            cold, warm = result["cold"], result["warm"]
            print(
                f"rep{rep} {name}: cold first {cold['first_query_ms']:.1f} ms, cold p50 {cold['latency_ms']['p50']:.2f}"
                f", warm p50 {warm['latency_ms']['p50']:.2f} ms, "
                + ", ".join(f"c={c} {p['qps']:.1f} q/s" for c, p in result["concurrency"].items())
                + f" ({result['process_wall_s']:.0f} s)",
                flush=True,
            )
    done = [rep for reps in reps_by_plan.values() for rep in reps]
    if not done:
        raise SystemExit(f"no (plan, repetition) finished: {failures}")
    with_encoder = [rep for rep in done if rep["runtime"]["encoder"]] or done
    env = capture_env(0, "cold+warm")
    env["extra_libs"] = {name: _lib(name) for name in EXTRA_LIBS}
    report = {
        "meta": {
            "dataset": str(dataset),
            "n_questions": done[0]["n_questions"],
            "n_histories": done[0]["n_histories"],
            "repetitions": args.repetitions,
            "plans": args.plans,
            "concurrency": args.concurrency,
            "warmup_queries": done[0]["warmup_queries"],
            "isolation": "same process for everything (test mode; cold is NOT a fresh process)"
            if args.in_process
            else "one fresh process per (plan, repetition)",
            "exclusive_note": args.exclusive_note,
            "runtime": with_encoder[0]["runtime"],
            "failures": failures,
            "node_load_start": load_start,
            "node_load_end": node_load(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_") and "PASS" not in k},
        },
        "env": env,
        "summary": aggregate(reps_by_plan, tuple(args.concurrency)),
        "repetitions": reps_by_plan,
    }
    (out_dir / "latency.json").write_text(json.dumps(report))
    (out_dir / "env.json").write_text(json.dumps(env, indent=2))
    (out_dir / "latency.md").write_text(render_markdown(report))
    print(f"wrote {out_dir}/latency.json and latency.md", flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} (plan, repetition) processes failed: {failures}")
    return out_dir


def _lib(name: str) -> str | None:
    from importlib import metadata

    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> Path | None:
    parser = argparse.ArgumentParser(description="Cold vs warm and concurrency retrieval latency per plan.")
    parser.add_argument("--dataset", required=True, help="dir with notes.jsonl, questions.jsonl and index/")
    parser.add_argument("--index-dir", default=None, help="default: <dataset>/index")
    parser.add_argument("--config", default="configs/retrieval.yaml")
    parser.add_argument("--plans", nargs="+", default=ALL_PLANS, choices=ALL_PLANS)
    parser.add_argument("--encoder", default="model", choices=["model", "stub"])
    parser.add_argument("--reranker", default="model", choices=["model", "stub"])
    parser.add_argument("--n-questions", type=int, default=None, help="questions per pass (default: all)")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--out", default=None, help="default: runs/latency-<dataset>")
    parser.add_argument("--exclusive-note", default=None, help="what the job script knows about node sharing")
    parser.add_argument("--in-process", action="store_true", help="tests only: no fresh process per measurement")
    parser.add_argument("--worker", default=None, choices=ALL_PLANS, help=argparse.SUPPRESS)
    parser.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        Path(args.worker_out).write_text(json.dumps(_measure_from_args(args, args.worker)))
        return None
    return run(args)


if __name__ == "__main__":
    main()
