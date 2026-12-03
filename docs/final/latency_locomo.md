# Retrieval latency: cold vs warm, concurrency 1 vs 3 (locomo)

- Questions per pass: 200 (evenly spaced over the question file, 10 histories); repetitions: 3; isolation: one fresh process per (plan, repetition); warm-up queries: 20.
- Host gpu-a6-8.zaratan.umd.edu (Slurm job 24372277), Intel(R) Xeon(R) Platinum 8468, 8 CPUs usable by the process, GPU: NVIDIA H100 80GB HBM3, 81559 MiB.
- Embedder Qwen/Qwen3-Embedding-0.6B on cuda:0 (NVIDIA H100 80GB HBM3); torch threads 1, faiss threads 1, thread environment {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OMP_WAIT_POLICY': 'PASSIVE', 'TOKENIZERS_PARALLELISM': 'false'}.
- Libraries: {'numpy': '2.5.4', 'rank-bm25': '0.2.2', 'faiss-cpu': '1.15.1', 'tiktoken': '0.14.0', 'sentence-transformers': '6.1.0', 'torch': '2.14.1', 'mem27': '0.1.0'}; extra: {'transformers': '5.19.0', 'tokenizers': '0.23.3', 'huggingface-hub': '1.33.0', 'pyyaml': '6.0.3'}; CUDA 13.0.
- Node exclusive: no; shared GPU node, job confined to 8 cores and 1 GPU, node load recorded below.

- Note: one_hop and bounded have two repetitions, not three. Their second repetition failed while importing a library from shared storage (a file reported missing that exists); the other six plans have three.

Every cell is the median over the repetitions of the per-repetition value; the second table gives the inter-quartile range (q1–q3) of the same cells. Latency is wall time of one `retrieve()` call in ms, reader excluded.

## Latency (median over repetitions)

| plan | cold first | cold p50 | cold p95 | warm p50 | warm p95 | c=1 p50 | c=1 p95 | c=1 q/s | c=3 p50 | c=3 p95 | c=3 q/s | q/s ratio c3/c1 | CPU s per wall s at c=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 2218.7 | 0.90 | 1.35 | 0.88 | 1.31 | 0.92 | 1.38 | 1055.4 | 3.69 | 5.87 | 804.0 | 0.78 | 1.35 |
| dense | 10357.7 | 17.50 | 195.75 | 17.43 | 17.76 | 17.41 | 113.57 | 25.0 | 50.11 | 342.14 | 35.9 | 1.06 | 1.31 |
| hybrid | 9126.2 | 18.08 | 80.81 | 17.98 | 19.52 | 18.02 | 63.73 | 19.9 | 58.28 | 131.46 | 25.2 | 1.28 | 1.03 |
| summary_first | 9435.2 | 17.18 | 128.68 | 17.12 | 18.09 | 17.13 | 89.40 | 31.3 | 51.93 | 120.87 | 34.9 | 1.48 | 1.47 |
| one_hop | 8525.7 | 17.98 | 70.02 | 17.89 | 18.97 | 18.07 | 111.40 | 25.8 | 48.15 | 275.31 | 36.6 | 1.42 | 1.44 |
| bounded | 8877.2 | 18.06 | 73.30 | 17.94 | 19.91 | 17.99 | 88.37 | 31.8 | 58.11 | 282.92 | 38.4 | 1.26 | 1.62 |
| hybrid_rerank | 18883.2 | 30.66 | 162.61 | 30.61 | 34.38 | 30.72 | 201.89 | 7.8 | 80.87 | 213.57 | 23.6 | 1.25 | 1.39 |
| hybrid_mmr | 10643.7 | 18.49 | 111.64 | 18.37 | 19.34 | 18.59 | 175.24 | 15.0 | 60.39 | 179.21 | 35.5 | 2.07 | 1.42 |

## Inter-quartile range over repetitions (q1–q3)

| plan | cold first | cold p50 | cold p95 | warm p50 | warm p95 | c=1 p50 | c=1 p95 | c=1 q/s | c=3 p50 | c=3 p95 | c=3 q/s | q/s ratio c3/c1 | CPU s per wall s at c=3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1545.2–2245.3 | 0.89–0.90 | 1.35–1.37 | 0.88–0.89 | 1.31–1.54 | 0.92–0.93 | 1.37–1.44 | 1030.5–1057.4 | 3.66–3.78 | 5.60–6.14 | 782.5–814.6 | 0.75–0.79 | 1.34–1.35 |
| dense | 9855.2–11288.6 | 17.12–17.57 | 141.39–207.48 | 17.03–17.53 | 17.67–17.78 | 17.14–17.43 | 86.05–183.42 | 22.2–29.5 | 47.95–53.14 | 247.59–787.56 | 24.1–40.6 | 0.85–1.43 | 0.88–1.61 |
| hybrid | 8573.3–9777.4 | 17.95–18.24 | 72.92–213.94 | 17.85–18.16 | 18.97–19.58 | 17.89–18.24 | 62.69–123.56 | 18.6–29.0 | 57.75–58.31 | 129.65–306.87 | 23.5–25.3 | 0.93–1.37 | 0.93–1.04 |
| summary_first | 8237.7–9508.4 | 17.18–17.45 | 100.84–818.88 | 17.07–17.33 | 17.68–18.17 | 17.11–17.39 | 75.60–761.03 | 18.9–36.5 | 49.96–54.28 | 115.97–1077.71 | 22.2–42.2 | 1.16–1.53 | 0.92–1.71 |
| one_hop | 8374.4–8677.0 | 17.96–18.01 | 66.49–73.56 | 17.83–17.94 | 18.77–19.17 | 18.06–18.08 | 88.45–134.35 | 21.7–29.8 | 43.18–53.12 | 194.93–355.70 | 30.9–42.3 | 1.42–1.42 | 1.17–1.71 |
| bounded | 8224.6–9529.7 | 17.99–18.12 | 71.51–75.10 | 17.86–18.02 | 19.46–20.37 | 17.92–18.06 | 72.26–104.48 | 25.9–37.7 | 57.96–58.26 | 194.56–371.28 | 33.4–43.4 | 1.19–1.34 | 1.39–1.84 |
| hybrid_rerank | 17294.1–22345.7 | 30.46–31.10 | 134.59–471.60 | 30.36–30.92 | 34.04–34.84 | 30.44–31.25 | 137.64–445.32 | 7.7–17.8 | 70.94–82.95 | 183.84–1242.95 | 15.5–29.1 | 1.11–2.13 | 0.88–1.66 |
| hybrid_mmr | 9934.8–12851.9 | 18.45–18.81 | 96.10–119.86 | 18.37–18.61 | 19.16–19.49 | 18.55–18.85 | 130.08–260.48 | 14.6–17.3 | 58.98–60.55 | 170.72–233.61 | 33.3–37.1 | 1.94–2.40 | 1.36–1.54 |

## Process start (not part of any latency above)

Median over repetitions, seconds. `process` is the whole worker process as seen from outside (interpreter start, imports, loads, all passes).

| plan | import torch | embedder load | reranker load | index load | process |
|---|---|---|---|---|---|
| bm25 | - | - | - | 0.84 | 23.1 |
| dense | 571.33 | 11.05 | - | 4.21 | 642.5 |
| hybrid | 582.52 | 5.97 | - | 3.72 | 666.3 |
| summary_first | 490.65 | 4.98 | - | 6.26 | 658.3 |
| one_hop | 578.60 | 9.13 | - | 6.71 | 658.2 |
| bounded | 559.28 | 9.62 | - | 6.20 | 642.8 |
| hybrid_rerank | 516.08 | 8.34 | 4.84 | 4.81 | 655.1 |
| hybrid_mmr | 696.76 | 10.23 | - | 3.87 | 783.1 |

Import torch + embedder load in the order the processes ran, seconds (the first one reads the files in whatever cache state the node had): 582.4 (dense), 588.5 (hybrid), 495.6 (summary_first), 525.8 (one_hop), 518.0 (bounded), 564.0 (hybrid_rerank), 1368.2 (hybrid_mmr), 1078.9 (dense), 485.9 (hybrid), 364.1 (summary_first), 336.6 (hybrid_rerank), 708.4 (hybrid_mmr), 522.7 (dense), 644.2 (hybrid), 689.9 (summary_first), 649.6 (one_hop), 619.8 (bounded), 528.6 (hybrid_rerank), 529.6 (hybrid_mmr).
Share of bytes in the OS page cache before loading, first such process (mincore; a network file system with its own cache reports 0): {'encoder_weights': {'bytes': 1191586416, 'resident_fraction': 0.0}, 'index_files': {'bytes': 29104165, 'resident_fraction': 0.0}}.

## Where the time goes (ms; median over repetitions)

| plan, pass | query embedding | index search | re-rank | packing | untimed rest |
|---|---|---|---|---|---|
| bm25, cold first query | 0.00 | 0.94 | 0.00 | 2217.75 | 0.04 |
| bm25, warm p50 | 0.00 | 0.70 | 0.00 | 0.18 | 0.01 |
| dense, cold first query | 8530.63 | 70.62 | 0.00 | 1231.08 | 0.06 |
| dense, warm p50 | 17.02 | 0.13 | 0.00 | 0.25 | 0.02 |
| hybrid, cold first query | 8181.81 | 42.57 | 0.00 | 901.76 | 0.08 |
| hybrid, warm p50 | 16.64 | 1.06 | 0.00 | 0.25 | 0.03 |
| summary_first, cold first query | 8558.03 | 50.20 | 0.00 | 639.76 | 0.09 |
| summary_first, warm p50 | 16.51 | 0.31 | 0.00 | 0.27 | 0.03 |
| one_hop, cold first query | 7597.53 | 43.74 | 0.78 | 883.53 | 0.09 |
| one_hop, warm p50 | 16.35 | 1.11 | 0.14 | 0.25 | 0.04 |
| bounded, cold first query | 7820.70 | 80.54 | 0.52 | 975.31 | 0.09 |
| bounded, warm p50 | 16.45 | 1.11 | 0.10 | 0.25 | 0.04 |
| hybrid_rerank, cold first query | 15857.56 | 57.41 | 1406.58 | 1496.27 | 0.17 |
| hybrid_rerank, warm p50 | 16.75 | 1.07 | 12.37 | 0.26 | 0.12 |
| hybrid_mmr, cold first query | 9592.51 | 101.30 | 0.00 | 1014.90 | 0.12 |
| hybrid_mmr, warm p50 | 16.39 | 1.71 | 0.00 | 0.26 | 0.05 |

`re-rank` is the cross-encoder for hybrid_rerank; for one_hop and bounded it is the cosine re-ranking of the expanded turns (no model call). MMR selection counts as index search.

## What these numbers mean

- **Cold** = the first pass over the questions in a fresh process, after the embedder and the indexes were loaded, with no warm-up query. Model load and index load are reported above, not inside it. `cold first` is the very first query; cold p50/p95 are over the whole first pass.
- **Not cold:** the OS page cache (it cannot be dropped without root; the first process of a job reads model and index files in whatever state the node had, later processes most likely from memory), and the index data itself, which is in RAM before the first query.
- **Warm** = the same questions again in the same process after 20 extra queries.
- **Concurrency** = closed-loop client threads in one Python process sharing the loaded retrievers; c=1 and c=3 both run after the warm pass. q/s = questions / wall time of the pass. Threads share the interpreter lock, so the `q/s ratio` column (1.0 = no gain, 3.0 = perfect scaling) and the CPU seconds per wall second are the measure of real parallelism. Tokenizer contention retries over all runs: 0.
- Failed (plan, repetition) processes: ["one_hop rep1: CalledProcessError: Command '['/scratch/zt1/project/cmsc848n/user/gsakthiv/scalable-agent-memory/.venv/bin/python', '-m', 'mem27.retrieval.latency', '--worker', 'one_hop', '--worker-out', 'runs/latency-locomo/raw/one_hop-rep1.json', '--dataset', 'data/locomo', '--config', 'configs/retrieval.yaml', '--encoder', 'model', '--reranker', 'model', '--concurrency', '1', '3', '--n-questions', '200']' returned non-zero exit status 1.", "bounded rep1: CalledProcessError: Command '['/scratch/zt1/project/cmsc848n/user/gsakthiv/scalable-agent-memory/.venv/bin/python', '-m', 'mem27.retrieval.latency', '--worker', 'bounded', '--worker-out', 'runs/latency-locomo/raw/bounded-rep1.json', '--dataset', 'data/locomo', '--config', 'configs/retrieval.yaml', '--encoder', 'model', '--reranker', 'model', '--concurrency', '1', '3', '--n-questions', '200']' returned non-zero exit status 1."].

## Node load

- start: {'loadavg': [4.76, 5.65, 7.0], 'gpus': ['0, NVIDIA H100 80GB HBM3, 0 %, 0 MiB'], 'gpu_processes': []}
- end: {'loadavg': [9.03, 8.59, 7.59], 'gpus': ['0, NVIDIA H100 80GB HBM3, 0 %, 0 MiB'], 'gpu_processes': []}
