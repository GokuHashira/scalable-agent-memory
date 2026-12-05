# Provenance: data, models and third-party systems

Everything an experiment in `docs/final/` depends on, with versions and checksums. Commands are run from the
repository root with `PYTHONPATH=src:.` in the `mem27` environment. Raw datasets are downloaded, never committed
(`data/` is git-ignored).

## Datasets

### LoCoMo

- **Source:** `locomo10.json` from https://github.com/snap-research/locomo (file `data/locomo10.json` in that
  repository; Maharana et al., ACL 2024; licence CC BY-NC 4.0). Save it as `data/raw/locomo/locomo10.json`.
- **Conversion:**
  ```bash
  python -m mem27.data.locomo --src data/raw/locomo/locomo10.json --out data/locomo
  ```
  (defaults `--dev-frac 0.2 --seed 0`). One note per turn with text `"<speaker>: <utterance>"`, shared images as
  their captions, one session-parent note per session; adversarial questions get the `_abs` suffix, an
  abstention reference answer and no gold evidence. Mapping details are in the module docstring of
  `src/mem27/data/locomo.py`; `data/locomo/stats.json` records the counts.
- **Counts:** 10 conversations, 272 sessions, 5,882 turns; 1,986 questions, split stratified by (type,
  abstention) with seed 0 into 397 dev and 1,589 test.

  | Type | All | Test |
  |---|---|---|
  | single-hop | 841 | 673 |
  | multi-hop | 282 | 225 |
  | temporal | 321 | 257 |
  | open-domain | 96 | 77 |
  | adversarial (abstention) | 446 | 357 |

  Accuracy is reported on the 1,589 test questions; turn recall@20 on the 1,230 test questions that have gold
  turns; the retrieval tables (`retrieval_table_locomo*.md`) use all 1,540 non-adversarial questions with gold
  evidence (dev and test). Mean history length is 20,260 cl100k tokens.

### LongMemEval_S

- **Source:** `longmemeval_s_cleaned.json` from the Hugging Face dataset
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned (Wu et al., LongMemEval, ICLR 2025). Save it as
  `data/raw/longmemeval/longmemeval_s_cleaned.json`.
- **Conversion used for all reported LongMemEval_S results:**
  ```bash
  python -m mem27.data.longmemeval --src data/raw/longmemeval/longmemeval_s_cleaned.json --out data/lme_s
  ```
  (defaults `--n-dev 100 --seed 0`). One history per question, one note per turn plus one session-parent note
  per session. Session ids are replaced by a salted hash so that no retriever or reader can key on LongMemEval's
  `answer_...` session names; the map back goes to `data/_audit/`, never next to the notes.
- **Earlier conversion** `data/lme_s_raw` (`python scripts/convert_lme_s.py`, which keeps the original session
  ids) is used only by `docs/final/skip_cascade_dense.md` and `skip_cascade_hybrid.md`.
- **Counts:** 500 questions, 246,750 turn notes and 23,867 session notes; split 100 dev / 400 test, stratified
  by (type, abstention), seed 0. 30 abstention questions (24 in test).

  | Type | All | Test |
  |---|---|---|
  | single-session-user | 70 | 56 |
  | single-session-assistant | 56 | 45 |
  | single-session-preference | 30 | 24 |
  | multi-session | 133 | 106 |
  | temporal-reasoning | 133 | 107 |
  | knowledge-update | 78 | 62 |

  Accuracy on the 400 test questions; turn recall@20 on the 376 test questions with gold turns; retrieval tables
  on the 470 non-abstention questions (dev and test).

### LongMemEval_S subset for the memory systems

```bash
python scripts/make_subset.py --dataset data/lme_s --split test --n 100 --seed 0 --out data/lme_s_100
```
Stratified by question type (largest remainder), seed 0: knowledge-update 16, multi-session 26,
single-session-assistant 11, single-session-preference 6, single-session-user 14, temporal-reasoning 27.
100 histories, 53,884 notes, of which 49,111 are turns (the rest are session-parent notes); the memory systems
ingest the 49,111 turns. The ids are in `docs/final/lme_s_100_ids.txt` (identical to
`data/lme_s_100/subset_ids.txt`).

### Checksums (sha256)

| File | sha256 |
|---|---|
| `data/raw/locomo/locomo10.json` | `79fa87e90f04081343b8c8debecb80a9a6842b76a7aa537dc9fdf651ea698ff4` |
| `data/locomo/notes.jsonl` | `5d9a91b91b56423fcdaf16f7468b56b4edf7ad580a41da40c0e27f7a34427fd9` |
| `data/locomo/questions.jsonl` | `5c3ea9ea5a853642beb999b1773cb9ef72d1506973d0c30f36f0ffb50e02d243` |
| `data/raw/longmemeval/longmemeval_s_cleaned.json` | `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442` |
| `data/lme_s/notes.jsonl` | `02f3d4822f51ea346e351ffa7229c1d03ca9ab75da263fdfb6594b5dbcb0c7c6` |
| `data/lme_s/questions.jsonl` | `2d92cc67b2d8849aa5ff3f18e23b584d25aa58b34d5caeefde87a1e9a97b9ec3` |
| `data/lme_s_100/notes.jsonl` | `dba7e16cc8629ce6fe5125c5772a67a08a511f929d10bc79f550891888a97116` |
| `data/lme_s_100/questions.jsonl` | `58513a00c6480c7cdf10d951a7c90db277ab3c57e3e3d36610451cc5e8eed083` |
| `docs/final/lme_s_100_ids.txt` | `03ed16ff2ec0a4684623ee37bf396abc7b28c9686910576c436ee8bfd8abe941` |

Check with `sha256sum <file>`. A converted file that differs from these checksums was produced from a different
raw file or a different version of the converter.

## Synthetic update streams

Generated by `src/mem27/data/synth.py` from `configs/synth_*.yaml` (CPU, deterministic for a given seed). Each
dataset directory holds `notes.jsonl` (base corpus), `updates.jsonl` (the stream: add / supersede / correct
operations in time order), `notes_final.jsonl`, `questions.jsonl`, `questions_stream.jsonl` (400 questions
spread over the stream) and `stats.json`; hidden ground truth goes to `data/_audit/<name>/`. All use update rate
`medium` and the other defaults in the YAML files.

| Dataset | Command | Seed | Base notes | Updates |
|---|---|---|---|---|
| `synth_10k` | `python -m mem27.data.synth --config configs/synth_10k.yaml --out data` | 0 | 5,468 | 4,532 |
| `synth_10k_s1` | `python -m mem27.data.synth --config configs/synth_10k.yaml --name synth_10k_s1 --seed 1 --out data` | 1 | 5,452 | 4,548 |
| `synth_10k_s2` | `python -m mem27.data.synth --config configs/synth_10k.yaml --name synth_10k_s2 --seed 2 --out data` | 2 | 5,366 | 4,634 |
| `synth_50k` | `python -m mem27.data.synth --config configs/synth_50k.yaml --out data` | 0 | 27,171 | 22,829 |
| `synth_100k` | `python -m mem27.data.synth --config configs/synth_100k.yaml --out data` | 0 | 54,490 | 45,510 |
| `synth_100k_s1` | `python -m mem27.data.synth --config configs/synth_100k.yaml --name synth_100k_s1 --seed 1 --out data` | 1 | 54,563 | 45,437 |
| `synth_100k_s2` | `python -m mem27.data.synth --config configs/synth_100k.yaml --name synth_100k_s2 --seed 2 --out data` | 2 | 54,502 | 45,498 |
| `synth_1m` | `python -m mem27.data.synth --config configs/synth_1m.yaml --out data` | 0 | 544,356 | 455,644 |

The seed and name of each generated dataset are recorded in its `stats.json` (`config`), so a regenerated
directory can be checked against these counts. `synth_1m` takes about 80 s and 0.5 GB on disk.

## Models

Revisions are the Hugging Face commit hashes of the snapshots the jobs served (`HF_HUB_OFFLINE=1`, newest
snapshot in the cache). Download a specific revision with, for example,
`huggingface-cli download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218`.

| Role | Model | Revision |
|---|---|---|
| Embedder (all retrieval and all memory systems) | `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| Reader; default memory-system writer | `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` |
| Judge; second writer | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |
| Third writer (sensitivity rows) | `Qwen/Qwen3-32B` | `9216db5781bf21249d130ec9da846c4624c16137` |
| Reranker control | `cross-encoder/ms-marco-MiniLM-L-6-v2` | `233902d25c440f23af6f7d6e94d2946bac0bee0a` |

Serving: vLLM 0.11.0 with transformers below 5 (vLLM 0.11.0 fails with transformers 5.x), one server per model,
context 32,768 tokens (Qwen3-32B: 16,384), OpenAI-compatible API. Reader
and judge share one H100 at 0.46 of GPU memory each (0.44 each in memory-system jobs, which also hold the
embedder); Qwen3-32B is served alone at 0.90–0.94 and swapped out before the reader and judge start. gpt-oss-20b
needs the tiktoken vocabularies offline (`TIKTOKEN_ENCODINGS_BASE`) and, on hosts with glibc older than 2.29, a
patched vLLM mixture-of-experts extension (`cluster/slurm_templates/patch_glibc_verneed.py`; see the comments in
`serve_llms.sh`).

Prompts: `configs/prompts/reader_locomo.txt` (LoCoMo reader), `configs/prompts/reader.txt` (LongMemEval reader),
`configs/prompts/judge.txt` (judge). Each `metrics.json` records the reader model, prompt path and prompt hash,
and the judge model.

## Third-party memory systems

| System | Code used | Version | Adapter | Environment |
|---|---|---|---|---|
| Mem0 | `mem0ai` from PyPI | 2.2.1 | `src/mem27/baselines/mem0_frozen.py`, `scripts/run_mem0_frozen.py` | `memsys` (`requirements-memsys.txt`) |
| A-Mem | the paper's code: `memory_layer.py` from https://github.com/WujiangXu/AgenticMemory | commit `f9a173dec325d84fcc97e7828775c7b241c33466` | `src/mem27/baselines/amem_frozen.py` (`--impl paper`), `scripts/run_amem_frozen.py` | `amem` (`requirements-amem.txt`) |
| A-Mem library (installed, not used in reported rows) | `agentic-memory` from https://github.com/agiresearch/A-mem | commit `ceffb860f0712bbae97b184d440df62bc910ca8d` | same adapter, `--impl library` | `amem` |
| All-Mem | reimplementation from the paper (arXiv:2603.19595); the authors' code is not public | in this repository, `allmem/allmem.py` | `src/mem27/baselines/allmem_frozen.py`, `scripts/run_allmem_frozen.py` | `mem27` |
| Graphiti (not reported) | `graphiti-core[relate]` | 0.32.1 with `relate-db` 1.0.1 | not part of the reported results | `graphiti` (`requirements-graphiti.txt`) |

Notes:

- **Mem0** runs with the frozen embedder, an in-memory Qdrant store (so both its semantic and BM25 scoring are
  active; BM25 via fastembed `Qdrant/bm25`), spaCy `en_core_web_sm` 3.8.0, writer temperature 0, telemetry off,
  and a counting client that records every writer call. Every stored memory is traced back to its source turn
  for turn recall. Offline use needs the fastembed and spaCy assets downloaded beforehand.
- **A-Mem** is run with the paper's implementation (`--impl paper`), which `build_local_amem.sh` checks out at
  the commit above; the published library does not implement the paper's note construction. Writer temperature 0
  (A-Mem's default is 0.7). Two bundle sets come from the same memory: the authors' retrieval (hits interleaved
  with their linked notes) and direct hits only (`amem_direct-*`).
- **All-Mem** deviates from the paper as documented in `allmem/allmem.py`: LLM-free online writing and one
  diagnosis call per 12 turns. Bundles are written for the paper setting (10 units) and budget-matched (20).
- Deviations shared by every system: the question is the retrieval query; 20 results and 2,048 tokens;
  open-weight writers of 8B–32B parameters, where the papers used GPT-4o-class models.

## Software versions recorded by the runs

From the `env` block of `metrics.json` and the latency reports (repository environment on the GPU nodes):
Python 3.12, numpy 2.5.4, faiss-cpu 1.15.1, rank-bm25 0.2.2, tiktoken 0.14.0, sentence-transformers 6.1.0,
torch 2.14.1, transformers 5.19.0, CUDA 13.0. The complete pins are in `requirements/lock/<env>.txt` for the
environments `mem27`, `vllm`, `memsys`, `amem` and `graphiti`.
