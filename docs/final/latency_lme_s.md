# Retrieval latency: cold vs warm, concurrency 1 vs 3 (lme_s)

- Questions per pass: 100 (evenly spaced over the question file, 100 histories); repetitions: 3; isolation: one fresh process per (plan, repetition); warm-up queries: 20.
- Host gpu-a6-5.zaratan.umd.edu (Slurm job 24372278), Intel(R) Xeon(R) Platinum 8468, 8 CPUs usable by the process, GPU: NVIDIA H100 80GB HBM3, 81559 MiB.
- Embedder Qwen/Qwen3-Embedding-0.6B on cuda:0 (NVIDIA H100 80GB HBM3); torch threads 1, faiss threads 1, thread environment {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_WAIT_POLICY': 'PASSIVE', 'TOKENIZERS_PARALLELISM': 'false'}.
- Libraries: {'numpy': '2.5.4', 'rank-bm25': '0.2.2', 'faiss-cpu': '1.15.1', 'tiktoken': '0.14.0', 'sentence-transformers': '6.1.0', 'torch': '2.14.1', 'mem27': '0.1.0'}; extra: {'transformers': '5.19.0', 'tokenizers': '0.23.3', 'huggingface-hub': '1.33.0', 'pyyaml': '6.0.3'}; CUDA 13.0.
- Node exclusive: no; shared GPU node, job confined to 8 cores and 1 GPU, node load recorded below.

- Note: hybrid has two repetitions, not three. Its second repetition failed while importing a library from shared storage (a file reported missing that exists); the other seven plans have three.

Every cell is the median over the repetitions of the per-repetition value; the second table gives the inter-quartile range (q1–q3) of the same cells. Latency is wall time of one `retrieve()` call in ms, reader excluded.

## Latency (median over repetitions)

| plan | cold first | cold p50 | cold p95 | warm p50 | warm p95 | c=1 p50 | c=1 p95 | c=1 q/s | c=3 p50 | c=3 p95 | c=3 q/s | q/s ratio c3/c1 | CPU s per wall s at c=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 2165.0 | 1.87 | 3.48 | 1.86 | 3.51 | 1.85 | 3.22 | 502.7 | 4.17 | 8.12 | 624.4 | 1.24 | 1.44 |
| dense | 8016.0 | 18.03 | 227.48 | 17.49 | 19.07 | 17.67 | 115.19 | 16.8 | 70.96 | 219.22 | 25.8 | 1.59 | 1.04 |
| hybrid | 10740.9 | 19.01 | 1370.96 | 18.50 | 20.39 | 19.06 | 128.17 | 17.7 | 75.93 | 256.28 | 31.4 | 1.86 | 1.41 |
| summary_first | 7379.3 | 17.88 | 76.79 | 17.72 | 18.78 | 17.96 | 100.66 | 17.0 | 63.56 | 117.52 | 44.9 | 2.18 | 1.97 |
| one_hop | 10899.0 | 19.18 | 259.01 | 18.98 | 20.62 | 19.33 | 157.68 | 16.0 | 73.85 | 199.13 | 32.1 | 2.00 | 1.43 |
| bounded | 8557.4 | 20.18 | 1054.60 | 19.52 | 21.16 | 19.48 | 348.71 | 12.8 | 72.53 | 549.44 | 17.1 | 1.07 | 0.78 |
| hybrid_rerank | 10812.5 | 72.02 | 1000.69 | 69.81 | 79.72 | 71.83 | 689.97 | 5.9 | 185.00 | 2396.54 | 5.6 | 0.90 | 0.54 |
| hybrid_mmr | 7632.5 | 19.73 | 139.56 | 19.13 | 20.98 | 19.84 | 868.91 | 8.7 | 74.53 | 372.99 | 27.0 | 1.69 | 1.27 |

## Inter-quartile range over repetitions (q1–q3)

| plan | cold first | cold p50 | cold p95 | warm p50 | warm p95 | c=1 p50 | c=1 p95 | c=1 q/s | c=3 p50 | c=3 p95 | c=3 q/s | q/s ratio c3/c1 | CPU s per wall s at c=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1910.3–2588.7 | 1.87–1.89 | 3.45–3.49 | 1.83–1.86 | 3.41–3.58 | 1.85–1.88 | 3.19–3.33 | 489.9–504.1 | 4.16–4.17 | 8.10–8.32 | 623.8–626.1 | 1.24–1.27 | 1.44–1.44 |
| dense | 7553.6–8528.8 | 17.74–18.07 | 187.76–350.10 | 17.29–17.73 | 18.67–19.40 | 17.48–17.97 | 111.85–249.35 | 12.8–20.4 | 67.90–73.89 | 199.09–320.20 | 23.2–32.0 | 1.41–2.26 | 0.97–1.32 |
| hybrid | 9757.0–11724.8 | 18.84–19.17 | 1141.46–1600.47 | 18.46–18.54 | 20.37–20.40 | 18.97–19.15 | 127.61–128.72 | 15.0–20.4 | 73.23–78.63 | 200.26–312.31 | 28.8–34.1 | 1.72–1.99 | 1.30–1.51 |
| summary_first | 5142.5–8967.2 | 17.79–17.92 | 72.77–217.63 | 17.63–17.80 | 18.44–18.85 | 17.81–18.08 | 79.22–182.56 | 17.0–25.0 | 59.97–63.86 | 105.42–150.83 | 40.9–46.0 | 1.80–2.41 | 1.81–2.04 |
| one_hop | 7458.8–11898.9 | 19.15–19.55 | 206.72–598.63 | 18.97–18.99 | 20.57–20.81 | 19.29–19.57 | 127.65–208.00 | 13.9–19.8 | 72.72–82.08 | 171.79–292.08 | 30.1–35.1 | 1.81–2.19 | 1.33–1.51 |
| bounded | 8205.6–17377.2 | 20.04–20.20 | 592.94–1100.12 | 19.35–19.52 | 21.01–21.30 | 19.36–19.53 | 232.85–486.54 | 10.2–18.0 | 69.88–90.24 | 545.89–990.62 | 12.6–17.2 | 0.91–1.20 | 0.55–0.79 |
| hybrid_rerank | 9315.6–14402.2 | 71.79–72.44 | 632.71–1030.40 | 69.48–69.89 | 78.92–79.95 | 71.72–71.94 | 616.89–721.32 | 5.7–6.4 | 181.17–191.95 | 2188.54–3561.34 | 5.5–6.1 | 0.85–1.04 | 0.53–0.59 |
| hybrid_mmr | 5852.5–8590.7 | 19.61–19.79 | 110.74–140.59 | 19.12–19.16 | 20.92–21.12 | 19.63–19.91 | 511.10–962.18 | 7.6–12.3 | 74.42–74.98 | 352.99–2269.77 | 16.4–27.8 | 1.29–2.49 | 0.76–1.30 |

## Process start (not part of any latency above)

Median over repetitions, seconds. `process` is the whole worker process as seen from outside (interpreter start, imports, loads, all passes).

| plan | import torch | embedder load | reranker load | index load | process |
|---|---|---|---|---|---|
| bm25 | - | - | - | 23.53 | 57.6 |
| dense | 544.14 | 3.54 | - | 29.55 | 658.0 |
| hybrid | 547.61 | 8.09 | - | 37.20 | 677.3 |
| summary_first | 474.68 | 8.36 | - | 89.00 | 654.6 |
| one_hop | 529.57 | 8.08 | - | 71.21 | 676.2 |
| bounded | 593.00 | 5.53 | - | 71.52 | 751.0 |
| hybrid_rerank | 582.40 | 5.84 | 5.01 | 42.22 | 753.0 |
| hybrid_mmr | 655.72 | 6.05 | - | 39.57 | 754.9 |

Import torch + embedder load in the order the processes ran, seconds (the first one reads the files in whatever cache state the node had): 547.7 (dense), 504.0 (hybrid), 483.0 (summary_first), 537.7 (one_hop), 964.4 (bounded), 1022.4 (hybrid_rerank), 825.1 (hybrid_mmr), 437.3 (dense), 370.5 (summary_first), 709.1 (one_hop), 500.2 (bounded), 582.6 (hybrid_rerank), 661.8 (hybrid_mmr), 655.6 (dense), 607.4 (hybrid), 595.2 (summary_first), 484.8 (one_hop), 599.9 (bounded), 587.6 (hybrid_rerank), 565.3 (hybrid_mmr).
Share of bytes in the OS page cache before loading, first such process (mincore; a network file system with its own cache reports 0): {'encoder_weights': {'bytes': 1191586416, 'resident_fraction': 1.0}, 'index_files': {'bytes': 283792070, 'resident_fraction': 0.0}}.

## Where the time goes (ms; median over repetitions)

| plan, pass | query embedding | index search | re-rank | packing | untimed rest |
|---|---|---|---|---|---|
| bm25, cold first query | 0.00 | 1.20 | 0.00 | 2163.81 | 0.04 |
| bm25, warm p50 | 0.00 | 1.25 | 0.00 | 0.59 | 0.01 |
| dense, cold first query | 6300.17 | 1.44 | 0.00 | 1406.04 | 0.07 |
| dense, warm p50 | 16.65 | 0.18 | 0.00 | 0.56 | 0.02 |
| hybrid, cold first query | 8286.47 | 15.01 | 0.00 | 2439.33 | 0.08 |
| hybrid, warm p50 | 16.21 | 1.59 | 0.00 | 0.63 | 0.03 |
| summary_first, cold first query | 6868.19 | 41.82 | 0.00 | 469.17 | 0.09 |
| summary_first, warm p50 | 16.64 | 0.44 | 0.00 | 0.58 | 0.03 |
| one_hop, cold first query | 10057.26 | 39.94 | 0.62 | 989.51 | 0.11 |
| one_hop, warm p50 | 16.62 | 1.61 | 0.09 | 0.60 | 0.04 |
| bounded, cold first query | 7386.33 | 46.55 | 0.69 | 1835.14 | 0.09 |
| bounded, warm p50 | 16.84 | 1.84 | 0.11 | 0.59 | 0.04 |
| hybrid_rerank, cold first query | 8173.52 | 94.72 | 1085.29 | 643.27 | 0.17 |
| hybrid_rerank, warm p50 | 16.73 | 1.91 | 49.90 | 0.65 | 0.23 |
| hybrid_mmr, cold first query | 6688.48 | 146.86 | 0.00 | 691.56 | 0.12 |
| hybrid_mmr, warm p50 | 16.25 | 2.27 | 0.00 | 0.51 | 0.05 |

`re-rank` is the cross-encoder for hybrid_rerank; for one_hop and bounded it is the cosine re-ranking of the expanded turns (no model call). MMR selection counts as index search.

## What these numbers mean

- **Cold** = the first pass over the questions in a fresh process, after the embedder and the indexes were loaded, with no warm-up query. Model load and index load are reported above, not inside it. `cold first` is the very first query; cold p50/p95 are over the whole first pass.
- **Not cold:** the OS page cache (it cannot be dropped without root; the first process of a job reads model and index files in whatever state the node had, later processes most likely from memory), and the index data itself, which is in RAM before the first query.
- **Warm** = the same questions again in the same process after 20 extra queries.
- **Concurrency** = closed-loop client threads in one Python process sharing the loaded retrievers; c=1 and c=3 both run after the warm pass. q/s = questions / wall time of the pass. Threads share the interpreter lock, so the `q/s ratio` column (1.0 = no gain, 3.0 = perfect scaling) and the CPU seconds per wall second are the measure of real parallelism. Tokenizer contention retries over all runs: 0.
- Failed (plan, repetition) processes: ["hybrid rep1: CalledProcessError: Command '['/scratch/zt1/project/cmsc848n/user/gsakthiv/scalable-agent-memory/.venv/bin/python', '-m', 'mem27.retrieval.latency', '--worker', 'hybrid', '--worker-out', 'runs/latency-lme_s/raw/hybrid-rep1.json', '--dataset', 'data/lme_s', '--config', 'configs/retrieval.yaml', '--encoder', 'model', '--reranker', 'model', '--concurrency', '1', '3', '--n-questions', '100']' returned non-zero exit status 1."].

## Node load

- start: {'loadavg': [3.78, 3.9, 3.78], 'gpus': ['0, NVIDIA H100 80GB HBM3, 0 %, 0 MiB'], 'gpu_processes': []}
- end: {'loadavg': [4.18, 3.81, 3.74], 'gpus': ['0, NVIDIA H100 80GB HBM3, 0 %, 0 MiB'], 'gpu_processes': []}
