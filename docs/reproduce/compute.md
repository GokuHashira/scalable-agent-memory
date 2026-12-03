# Compute: hardware, cost per experiment, lessons for rerunning

## Hardware and software

- **GPU jobs:** one NVIDIA H100 80 GB (HBM3) per job, 8 CPU cores and 32–64 GB of host memory, on a Slurm
  cluster whose compute nodes have no internet access. GPU nodes were shared with other users' jobs (Slurm
  confines each job to its own cores and GPU).
- **CPU tests:** every GPU job was preceded by its `test_*_cpu.sh` pre-submission test on a standard CPU node
  (4–16 cores, 30–40 minutes at most), with the real embedder on CPU and a fake or stub LLM endpoint.
- **Serving:** vLLM 0.11.0; reader and judge on the same GPU (0.46 of memory each), Qwen3-32B alone (0.90–0.94).
- **Storage:** the repository, environments, model cache and run directories lived on a network filesystem that
  is fast for large files and slow for many small ones (see the lessons below).

Model revisions and library versions: `docs/reproduce/provenance.md`.

## Wall time per experiment

GPU hours equal wall-clock hours, since every job used one GPU. Times are from the project's run log and Slurm
accounting; they include model-server start-up (2–5 minutes per server with node-local environments, much more
before them).

### Retrieval, reader and judge

| Experiment | Job | Wall time (= GPU hours) |
|---|---|---|
| LoCoMo: indexes, six plans, recall table, cascades | `dataset_gpu.sbatch locomo` | 7 min |
| LongMemEval_S: the same (index build: BM25 32 s, dense 588 s, summaries 233 s, links 43 s) | `dataset_gpu.sbatch lme_s` | 38 min |
| LoCoMo: reader and judge over 10 run directories (15,890 answers) | `eval_gpu.sbatch` | reader about 1 h; judge 68 min, of which 28 min server start-up before node-local environments |
| LoCoMo: whole-history baseline, reader and judge | `eval_gpu.sbatch` | 17 min |
| LongMemEval_S: reader and judge over 10 run directories | `eval_gpu.sbatch` | 21 min |
| LoCoMo controls (rerank, MMR), then reader and judge | `controls_gpu.sbatch`, `eval_gpu.sbatch` | 4 min + 19 min |
| LongMemEval_S controls, then reader and judge | `controls_gpu.sbatch`, `eval_gpu.sbatch` | 30 min + 7 min |
| LoCoMo simple-plan ingestion cost, R0/R1/R2 | `ingest_cost_gpu.sbatch locomo R0 R1 R2` | 20 min |

### Memory systems (ingest + reader + judge in one job)

| System | LoCoMo, writer Qwen3-8B | LoCoMo, gpt-oss-20b | LoCoMo, Qwen3-32B | LongMemEval_S subset (100 q), Qwen3-8B |
|---|---|---|---|---|
| All-Mem | 66 min (+12 min separate judge job) | 41 min | 87 min | 66 min |
| Mem0 | 46 min | 70 min | 3 h 20 min | 4 h 16 min |
| A-Mem | 71 min; repeat with direct hits 108 min | 98 min | 7 h 17 min | 5 h 31 min |

Per-turn ingestion time and LLM tokens for each run are in `docs/final/memory_systems_results.md` and in each
run's `maintenance.json`. With Qwen3-32B the KV cache holds only about 18K tokens at 0.90 of the GPU, so Mem0's
roughly 9K-token prompts run about two at a time; size the time limit accordingly.

### Update streams and latency (no LLM)

| Experiment | Wall time |
|---|---|
| `synth_10k` (18 combinations) | 15 min |
| `synth_10k_s1`, `synth_10k_s2`, `synth_100k`, `synth_100k_s1`, `synth_100k_s2` | not recorded per job; planned at about 8 GPU hours together with the 50K job |
| `synth_50k`, scaling preset | 38 min |
| `synth_1m` (h5 preset plus hybrid, bounded with HNSW links, summary_first R1) | about 4 h 30 min over two jobs; the first combination alone (dense, exact search, live embedding of 455,644 updates) took 7,852 s |
| Latency, LoCoMo (200 questions, 8 plans, 3 repetitions, one process each) | 3 h 52 min |
| Latency, LongMemEval_S (100 questions) | 4 h 21 min |

Most of the latency jobs' time is process start-up (importing torch and loading the embedder in 24 fresh
processes), not queries.

## Service units

The cluster billed a 1-GPU, 8-core H100 job at about 145 service units (SU) per hour (Slurm accounting). The whole
project (all GPU jobs and CPU tests, including failures and repeats) used **about 8.6 thousand SU**. On the order
of a thousand SU of that went to jobs that failed, were cancelled or were repeated: most of it to the first
attempts at serving the two LLMs on the cluster (version mismatches, an offline vocabulary download, two servers
starting at once, slow imports), the rest to a cancelled Graphiti run, a cancelled Mem0 run with the 32B writer on
the LongMemEval_S subset, and a stream job that ran an unintended combination. None of the reported numbers comes
from a failed job. CPU tests cost under 100 SU in total.

The wall times listed above add up to about 50 GPU hours, plus the five stream jobs whose times were not recorded
individually. The largest single items for a rerun are A-Mem with the 32B writer (7.3 h), A-Mem and Mem0 on the
LongMemEval_S subset (5.5 h and 4.3 h), the two latency jobs (8.2 h together) and the 1M stream (about 4.5 h).
SU rates depend on the site's billing weights; on another cluster, budget in GPU hours.

## Run-to-run noise

- Batched vLLM serving is not bit-reproducible, even at temperature 0. Two A-Mem runs on LoCoMo with identical
  settings scored 53.2 and 54.5: a difference of 1.3 accuracy points, 95% CI [−0.6, +3.1]. Treat differences of
  about a point between rows as noise.
- A teammate reran one of our configurations on another cluster with a different serving stack: accuracy agreed
  within 0.5 points, but about 8% of individual answers differed.
- Timings (latency, per-update maintenance, seconds per ingested turn) depend on hardware and on other jobs on the
  node; the latency reports record node load and library versions.

## Lessons that matter when rerunning

1. **Run from node-local environments, not from the network filesystem.** Importing vLLM opens thousands of small
   files; from the network filesystem that took 12–14 minutes per process (about 0.4 s per small file under
   load), twice per model. The `build_local_*.sh` templates pack each environment into one archive; jobs unpack
   it onto node-local disk in about 25 s and `import vllm` then takes about 5 s. The same applies to the Mem0,
   A-Mem and Graphiti environments. The repository environment was still imported from the network filesystem,
   which is why the latency jobs spend minutes per process starting up; a node-local copy would help there too.
2. **Start two vLLM servers one after the other.** Started together, each profiles GPU memory while the other is
   loading, and the second gets a negative KV-cache budget. `--gpu-memory-utilization` is each server's own share
   of the whole GPU, not a cumulative total; keep the shares of all servers in a job below about 0.95 in sum.
   `serve_llms.sh` does both.
3. **Use per-job ports.** Two jobs on the same node share `127.0.0.1`; with fixed ports one job silently used the
   other's judge server. `serve_llms.sh` derives the ports from the job id, refuses to start next to a foreign
   server, and on exit kills only its own process tree (killing by process name once took down another job's
   writer).
4. **Cap writer output for Graphiti.** With greedy decoding, Qwen3-8B sometimes repeats one extracted fact until the
   16,384-token limit, and Graphiti retries the identical request; this made a 20-turn preflight take 18 minutes.
   A 4,096-token reply cap and Graphiti's own default temperature (1.0) fixed it. Graphiti on all ten LoCoMo
   conversations on one GPU would take about 9 hours; split the conversations across GPUs (about 3 h each).
5. **`sbatch --export` splits its value at commas.** `--export=ALL,STREAM_ARGS="--combo plan=bounded,ann=hnsw"`
   passes a truncated value and silently runs a different combination. Export such variables in the shell and use
   `sbatch --export=ALL`; for the stream driver, check the resolved combinations with `--list` first.
6. **Compute nodes are offline.** Download models, the tiktoken vocabularies for gpt-oss-20b, spaCy's
   `en_core_web_sm` and fastembed's `Qdrant/bm25` beforehand, and run with `HF_HUB_OFFLINE=1`.
7. **Do not write two kinds of metrics to the same file.** Retrieval-only reports now go to
   `retrieval_metrics.json`; accuracy stays in `metrics.json`. Recompute metrics into a new file name
   (`--out-name`) rather than over the released ones.
8. **Prefer few long jobs.** Each LLM job pays several minutes of server start-up; the evaluation, memory-system
   and stream drivers process all run directories or combinations in one Python process and cache every LLM reply
   (`runs/_cache/`, `llm_cache.sqlite`, Mem0 per-history checkpoints), so a job that hits its time limit can be
   resubmitted and resumes.
9. **Check the reader before the judge.** `eval_gpu.sbatch` answers everything with the reader first and starts the
   judge afterwards, so a judge start-up failure (exit code 3) costs no reader work; rerun the judge alone with
   `judge_gpu.sbatch`.
