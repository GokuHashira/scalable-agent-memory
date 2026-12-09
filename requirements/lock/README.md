# Exact environment lock files

These are exact `uv pip freeze` snapshots (taken 2026-12-03, Python 3.12.15) of the five environments that
produced the results in `docs/final/` (except the Graphiti row; see `graphiti.txt` below). The `requirements*.txt` files in the repository root are the looser
specifications the environments were built from; use these lock files to rebuild an environment exactly, e.g.
`uv venv --python 3.12.15 env && uv pip install --python env/bin/python -r requirements/lock/mem27.txt`.

- `mem27.txt`: the repository's own environment (`.venv`): analysis, tests, the simple retrieval plans, metrics
  and bootstrap. The editable install of this repository is listed as a comment; install it with `pip install -e .`.
- `vllm.txt`: vLLM serving of the reader, the judge and the memory-writer models.
- `memsys.txt`: Mem0 runs.
- `amem.txt`: A-Mem runs.
- `graphiti.txt`: the graphiti-core 0.32.1 (Relate) environment, which did not produce a reported number. The
  reported Graphiti row used graphiti-core 0.31.2 with Kuzu via `experiments/graphiti_locomo/`, in a separate
  environment with no lock file here; its pins are in `experiments/graphiti_locomo/README.md`.

The first line of each file gives the Python version.
