# Mem0 and A-Mem against a local OpenAI-compatible endpoint (install report)

Reported Dec 1, 2026 (second cluster). Answer: **yes for both — neither needs an OpenAI-only code path.**

| | Mem0 | A-Mem |
|---|---|---|
| Package | `mem0ai==2.2.1` (`requirements-memsys.txt`) | paper code `WujiangXu/AgenticMemory@f9a173d` (`--impl paper`) + `agentic-memory` library pin (`requirements-amem.txt`) |
| Environment | `envs/memsys` (Python 3.12 venv) | `envs/amem` (Python 3.12 venv) |
| Writer | `Qwen/Qwen3-8B` served by vLLM 0.11.0 on the job's GPU (Mem0's `vllm` LLM provider, `vllm_base_url`) | same endpoint; A-Mem's `OpenAIController` with its client pointed at it |
| Embedder | `Qwen/Qwen3-Embedding-0.6B` through `mem27`'s `CountingEncoder` | same |
| Vector store | local Qdrant per history (`runs/mem0-*/h/<history>/stores`) | in-memory (paper: cosine matrix; library: ChromaDB) |
| Adapter | `scripts/run_mem0_frozen.py` (main branch) | `scripts/run_amem_frozen.py` (main branch) |
| Runs on LongMemEval_M histories | yes (one or five histories per GPU) | yes |

Blockers found and fixed on the second cluster (none in the adapters):

1. Mem0 writes an audit-log SQLite database to `$MEM0_DIR` (default `~/.mem0/history.db`). Several Mem0
   processes on NFS lock each other out (`sqlite3.OperationalError: database is locked`). Fix: a node-local
   `MEM0_DIR` per task (`experiments/studies/t_memsys.sh`). The log is not part of the memory and does not change results.
2. `fastembed` (Mem0's BM25 encoder) downloads `Qdrant/bm25` on first use; set `FASTEMBED_CACHE_PATH` to a shared
   cache (done in `experiments/studies/env_nexus.sh`) so nodes without internet still work.
3. A-Mem imports `litellm`; set `LITELLM_LOCAL_MODEL_COST_MAP=True` so it does not fetch a price table.

Known writer-side noise (counted, not dropped, by the adapter): with Qwen3-8B, Mem0 occasionally gets a reply it
cannot parse (`add failed: 'str' object has no attribute 'get'`; 3 so far in the first LongMemEval_M history checked). The
main runs measured 0.8% failed adds on LongMemEval_S; the final rate per history is in each `maintenance.json`.
