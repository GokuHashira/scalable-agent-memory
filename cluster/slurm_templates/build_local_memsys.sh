#!/bin/bash
# Build the self-contained environment for the third-party memory systems (Mem0 and friends) that GPU jobs
# unpack onto node-local disk. Same reason and method as build_local_env.sh: importing mem0, spaCy, torch and
# qdrant from the scratch filesystem takes many minutes per process; one archive read sequentially does not.
#
# Installs under /tmp/${USER}_memsysenv (the path jobs unpack to), checks the imports and the offline assets
# (spaCy model inside the environment; fastembed BM25 files in ${SCRATCH_ROOT}/.cache/fastembed), and writes
# ${SCRATCH_ROOT}/envs/memsys_local.tar.
#   bash scripts/slurm/build_local_memsys.sh

set -euo pipefail
SCRATCH_ROOT=${SCRATCH_ROOT:?set SCRATCH_ROOT to your project directory}
LOCAL=/tmp/${USER}_memsysenv
UV=${SCRATCH_ROOT}/envs/mem27/bin/uv

rm -rf "${LOCAL}"
mkdir -p "${LOCAL}"
export UV_CACHE_DIR=${LOCAL}/uvcache UV_PYTHON_INSTALL_DIR=${LOCAL}/uvpy XDG_CACHE_HOME=${LOCAL}/xdg TMPDIR=${LOCAL}
export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_BUILDS=1 RAYON_NUM_THREADS=2
export TOKIO_WORKER_THREADS=2 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed

date +"%T python"
"${UV}" python install --no-bin 3.12
"${UV}" venv "${LOCAL}/memsys" --python 3.12
date +"%T packages"
"${UV}" pip install --python "${LOCAL}/memsys/bin/python" \
  "mem0ai==2.2.1" spacy fastembed faiss-cpu "sentence-transformers>=3.0" "transformers>=4.51" qdrant-client \
  "openai>=1.40" rank-bm25 tiktoken pyyaml numpy \
  "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"

date +"%T checks"
export MEM0_TELEMETRY=False FASTEMBED_CACHE_PATH=${SCRATCH_ROOT}/.cache/fastembed OMP_NUM_THREADS=1
"${LOCAL}/memsys/bin/python" - <<'PY'
import importlib.metadata as md
import os

import spacy
from fastembed import SparseTextEmbedding
from mem0 import Memory  # noqa: F401
from qdrant_client import QdrantClient

spacy.load("en_core_web_sm")
QdrantClient(location=":memory:")
list(SparseTextEmbedding("Qdrant/bm25", cache_dir=os.environ["FASTEMBED_CACHE_PATH"]).embed(["offline check"]))
print("mem0", md.version("mem0ai"), "torch", md.version("torch"), "spacy", md.version("spacy"), "fastembed ok")
PY

date +"%T archive"
rm -rf "${LOCAL}/uvcache" "${LOCAL}/xdg"
tar -C /tmp -cf "${SCRATCH_ROOT}/envs/memsys_local.tar.part" "$(basename "${LOCAL}")"
mv "${SCRATCH_ROOT}/envs/memsys_local.tar.part" "${SCRATCH_ROOT}/envs/memsys_local.tar"
ls -la "${SCRATCH_ROOT}/envs/memsys_local.tar"
rm -rf "${LOCAL}"
date +"%T done"
echo "memory-system environment archive built OK"
