# Graphiti on LoCoMo (frozen setup)

The adapter and scripts that produced the **reported Graphiti row** on LoCoMo.

- **Adapter:** `graphiti_kuzu_frozen.py` — graphiti-core **0.31.2** with the embedded **Kuzu** driver
  (in-memory), the project's Qwen3-Embedding-0.6B encoder and a counted Qwen3-8B writer. One bundle per
  question for all 1,986 questions under the 2,048-token / 20-result budget, plus `maintenance.json`
  (cost per ingested turn). No reader, no judge.
- **Writer temperature: 1.0** (graphiti's default). At temperature 0 the writer loops on one fact to the
  completion cap; 1.0 avoids that. `turns_failed` is reported per conversation in `maintenance.json`.
- **Hardware:** one node with **4× RTX A6000** (49 GB each). The writer and embedder share each GPU.

> This adapter — **not** `src/mem27/baselines/graphiti_frozen.py` (graphiti-core 0.32, Relate) — produced the
> reported number. The 0.32 adapter did not produce a reported result in this environment.

## Run (from the repository root)

Required env: `HF_HOME` (HuggingFace cache with the pinned model revisions). Optional: `VLLM`
(vLLM 0.11.0 entrypoint, default `vllm`), `PY` (python of the graphiti-core 0.31.2 venv, default `python`).

Four shards across the four GPUs, then merge:

```bash
HF_HOME=<hf cache> VLLM=<vllm 0.11.0> PY=<graphiti venv python> \
  bash experiments/graphiti_locomo/run_graphiti_t1.sh
```

If one conversation stalls (a CPU-bound graphiti/Kuzu loop), rerun just that history, then re-merge:

```bash
HF_HOME=<hf cache> VLLM=<vllm 0.11.0> PY=<graphiti venv python> HIST=conv-43 \
  bash experiments/graphiti_locomo/run_conv43.sh
```

Both write to `runs/graphiti-locomo-t1/` (`bundles.jsonl`, `maintenance.json`, `partial/`, `raw/`).

## Pinned versions

- graphiti-core 0.31.2 (Kuzu), vLLM 0.11.0, transformers 4.57.6, torch 2.8.0
- writer `Qwen/Qwen3-8B` rev `b968826d9c46dd6066d109eabc6255188de91218`
- encoder `Qwen/Qwen3-Embedding-0.6B` rev `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` (1024-d)
