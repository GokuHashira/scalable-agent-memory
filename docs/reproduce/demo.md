# CPU demo: the pipeline in miniature

`scripts/demo.py` runs the whole reader-free pipeline end to end on a toy dataset in well under a minute on a
laptop CPU. It needs no GPU, downloads no model and uses no network. It only calls the project's own entry points,
the same ones the cluster runs use; the models are replaced by deterministic stand-ins.

## Command

From the repository root, with the project's environment active:

```bash
PYTHONPATH=src:. python scripts/demo.py                       # output goes to a new temporary directory
PYTHONPATH=src:. python scripts/demo.py --out demo_out --questions 6
```

`--questions N` (default 6, minimum 2) sets the number of histories. Each history has one question, and the last
question is an abstention question with no gold turn. Running again into the same `--out` replaces that
directory's `data/` and `runs/`. The script refuses to write into a non-empty directory it did not create.

The test `tests/test_demo.py` runs the demo in-process with 4 questions. It checks that every run wrote bundles,
that every recall value is in [0, 1], that the summary names every run, and that a re-run gives the same recall.

## What it does

| step | code called | stand-in |
|---|---|---|
| 1. Toy dataset: 6 histories x 4 sessions x 8 turns (192 turns). A fact ("my X is Y") is planted in one gold session, or in two for the multi-session question. | `mem27.retrieval.fixture.generate`, the generator behind the test fixture, at a smaller size | synthetic text |
| 2. BM25 and dense indexes, then three plans: `bm25`, `dense` and `hybrid` (RRF). Evidence is packed under the shared 2,048-token / 20-turn budget. | `mem27.retrieval.indexing.main`, `mem27.retrieval.runner.main` (`pack_to_budget` inside every retriever) | `StubEncoder` (hashed bag of words) instead of Qwen3-Embedding |
| 3. All-Mem memory bank per history, with retrieval in the paper setting (`allmem`, at most 10 anchors) and the budget-matched setting (`allmem_k20`) | `mem27.baselines.allmem_frozen.main` with `CostLLM` and `CountingEncoder` | `FakeOpenAIServer` on 127.0.0.1 as the writer LLM. It answers every diagnosis call with `{}` and reports word counts as tokens. |
| 4. Reader-free scoring: session recall@5/@20 and turn recall@20, plus a bootstrap 95% interval of turn recall | `mem27.retrieval.metrics.evaluate`, `mem27.eval.bootstrap.single_bootstrap` | none |

Every run directory under `<out>/runs/` holds a `bundles.jsonl` in the shared contract, the same format the reader
and judge consume, and a `retrieval_metrics.json`. The All-Mem runs also hold `maintenance.json` with the cost
counters. The printed summary is saved as `<out>/summary.txt`.

## Expected output

This is a real run on one standard CPU node (4 cores, `OMP_NUM_THREADS=2`), trimmed. Output paths are replaced
with `<out>`.

```text
[00:54:11] 1/4 writing the toy dataset to <out>/data/demo
    6 histories x 4 sessions x 8 turns = 192 turns
[00:54:12] 2/4 building indexes and running plans: bm25, dense, hybrid
...
[00:54:13] 3/4 building All-Mem memory banks with the stand-in writer LLM
6 histories, writer stand-in-writer, encoder stub-hash
00:54:41 fx000: 32 turns, 3 LLM calls, 1078 LLM tokens, 1s, ops {'split': 0, 'merge': 0, 'update': 0}
...
[00:54:42] 4/4 scoring retrieval (no reader, no judge)

====================================================================================================
WORKED EXAMPLE  (* = gold turn; each run's top 2 evidence turns, ends of turns shown)
Question fx003 (multi-session): 'what is my lodropelogarqui'  answer: quilo
  gold turn fx003:s2:4: ...gargartu bofi pemi nelfiqui nelfiqui by the way my lodropelogarqui is quilo
  gold turn fx003:s3:4: ...romi figarlo fishaxu figarxu nelfifi by the way my lodropelogarqui is quilo
  bm25         2 turns,   75 tokens, gold at rank 1
    * fx003:s2:4     ...pemi nelfiqui nelfiqui by the way my lodropelogarqui is quilo
    * fx003:s3:4     ...ishaxu figarxu nelfifi by the way my lodropelogarqui is quilo
  dense       20 turns,  450 tokens, gold at rank 1
  hybrid      20 turns,  448 tokens, gold at rank 1
  allmem      10 turns,  269 tokens, gold at rank 1
  allmem_k20  20 turns,  494 tokens, gold at rank 1
  (each run lists the same two gold turns as its top 2)

RETRIEVAL RECALL  (abstention question excluded; S = session, T = turn; tiny n, so wide intervals)
| run         | n | S-R@5 | S-R@20 | T-R@20 | T-R@20 95% CI | mean tokens |
|-------------|---|-------|--------|--------|---------------|-------------|
| bm25        | 5 | 1.000 | 1.000  | 1.000  | [1.00, 1.00]  |        34.8 |
| dense       | 5 | 1.000 | 1.000  | 1.000  | [1.00, 1.00]  |       441.0 |
| hybrid      | 5 | 1.000 | 1.000  | 1.000  | [1.00, 1.00]  |       439.2 |
| allmem      | 5 | 1.000 | 1.000  | 1.000  | [1.00, 1.00]  |       247.2 |
| allmem_k20  | 5 | 1.000 | 1.000  | 1.000  | [1.00, 1.00]  |       481.7 |

INGEST COST PER TURN  (192 turns; the three plans share one bm25 + one dense index)
| system                | LLM calls | LLM tokens | embedded texts |
|-----------------------|-----------|------------|----------------|
| bm25 / dense / hybrid |     0.000 |        0.0 |          1.000 |
| All-Mem               |     0.094 |       33.4 |          1.000 |
All-Mem memory operations over all histories: {'split': 0, 'merge': 0, 'update': 0}

Not shown: answer accuracy (needs a real reader and judge model); real embeddings (stub hashing encoder);
real All-Mem memory operations (stand-in writer LLM; token counts are word counts from the stand-in).
Outputs: <out>   runtime: 32.4s
====================================================================================================
```

How to read it:

- Every system finds the planted fact. The toy questions repeat the fact's made-up keyword word for word, so the
  task is easy on purpose. The recall table checks that the pipeline works; it is not a comparison of the systems.
- BM25 returns only the turns that share a word with the question, so its bundle is tiny (35 tokens on average).
  For the abstention question it returns nothing. Dense and hybrid always fill the 20-turn budget.
- All-Mem makes one writer-LLM call per 12-turn batch (3 per 32-turn history, 0.094 per turn). The retrieval plans
  make none. All-Mem and the dense index each embed every turn once (1.0 per turn). The stand-in writer proposes
  no split, merge or update, so All-Mem's bank holds one unit per turn.

## Runtime

On one standard CPU node with 2 threads: 32 s inside the script and 50 s wall clock including interpreter start-up.
Most of that time goes to importing libraries from network storage. The demo itself (indexes, five runs, scoring)
takes a few seconds. Peak memory is about 130 MB. The test (`tests/test_demo.py`, 4 questions, run twice) takes
about 40 s.

## What it does not show

- **Answer accuracy.** Answering needs a reader model and grading needs a judge model. The demo stops at the
  evidence bundles, which is where the reader-free metrics apply. A stand-in reader would produce an accuracy
  number with no meaning, so the demo uses none.
- **Real retrieval quality.** The encoder is a hashing stub, and the data is synthetic and easy. The real numbers
  come from Qwen3-Embedding-0.6B on LongMemEval and LoCoMo, run on a GPU.
- **Real memory maintenance.** With a stand-in writer, All-Mem never splits, merges or updates units, and its
  token counts are word counts reported by the stand-in. The counters themselves are real: every call goes through
  `CostLLM` over HTTP, exactly as with a served model.
- **Mem0, A-Mem and Graphiti.** Each needs its own environment, so the demo leaves them out.

The only external file involved is tiktoken's `cl100k_base` vocabulary, used to count tokens. It is fetched once
on a machine that has never used it and cached after that. If it is already in tiktoken's cache, the demo runs
fully offline.
