#!/bin/bash
# Build the self-contained environment for A-Mem that GPU jobs unpack onto node-local disk. Same reason and
# method as build_local_memsys.sh: importing torch, chromadb and litellm from the scratch filesystem takes
# minutes per process; one archive read sequentially does not.
#
# Installs requirements-amem.txt under /tmp/${USER}_amemenv (the path jobs unpack to), adds the paper code
# (memory_layer.py from github.com/WujiangXu/AgenticMemory at the pinned commit) as <environment>/amem_paper,
# downloads the NLTK tokenizer data to ${SCRATCH_ROOT}/.cache/nltk_data, checks the imports offline-style, and
# writes ${SCRATCH_ROOT}/envs/amem_local.tar. Needs internet access: run it on a login node, from the repo root.
#   bash scripts/slurm/build_local_amem.sh

set -euo pipefail
SCRATCH_ROOT=${SCRATCH_ROOT:?set SCRATCH_ROOT to your project directory}
REPO_DIR=$(pwd -P)
LOCAL=/tmp/${USER}_amemenv
UV=${SCRATCH_ROOT}/envs/mem27/bin/uv
PAPER_COMMIT=f9a173dec325d84fcc97e7828775c7b241c33466
PAPER_SHA256=dd8f871da00a57a2218de63ba9792336dd5bf040ec4502beaea22739bd865d3c      # of memory_layer.py at that commit
PAPER_RAW=https://raw.githubusercontent.com/WujiangXu/AgenticMemory/${PAPER_COMMIT}
[[ -f "${REPO_DIR}/requirements-amem.txt" ]] || { echo "run from the repo root" >&2; exit 1; }

rm -rf "${LOCAL}"
mkdir -p "${LOCAL}"
trap 'rm -rf "${LOCAL}"' EXIT
export UV_CACHE_DIR=${LOCAL}/uvcache UV_PYTHON_INSTALL_DIR=${LOCAL}/uvpy XDG_CACHE_HOME=${LOCAL}/xdg TMPDIR=${LOCAL}
export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_BUILDS=1 RAYON_NUM_THREADS=2
export TOKIO_WORKER_THREADS=2 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed

date +"%T python"
# --no-bin and UV_PYTHON_BIN_DIR: uv otherwise links python3.12 into ~/.local/bin, outside the scratch boundary
export UV_PYTHON_BIN_DIR=${LOCAL}/uvbin
"${UV}" python install --no-bin 3.12
"${UV}" venv "${LOCAL}/amem" --python 3.12
date +"%T packages"
"${UV}" pip install --python "${LOCAL}/amem/bin/python" -r "${REPO_DIR}/requirements-amem.txt"

date +"%T paper code"
mkdir -p "${LOCAL}/amem/amem_paper"
curl -fsSL "${PAPER_RAW}/memory_layer.py" -o "${LOCAL}/amem/amem_paper/memory_layer.py"
curl -fsSL "${PAPER_RAW}/LICENSE" -o "${LOCAL}/amem/amem_paper/LICENSE"
echo "${PAPER_COMMIT}" > "${LOCAL}/amem/amem_paper/COMMIT"
echo "${PAPER_SHA256}  ${LOCAL}/amem/amem_paper/memory_layer.py" | sha256sum -c -

date +"%T checks"
export LITELLM_LOCAL_MODEL_COST_MAP=True ANONYMIZED_TELEMETRY=False OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export NLTK_DATA=${SCRATCH_ROOT}/.cache/nltk_data
export HF_HOME=${SCRATCH_ROOT}/.cache/huggingface TIKTOKEN_CACHE_DIR=${SCRATCH_ROOT}/.cache/tiktoken
PYTHONPATH="${REPO_DIR}/src:${REPO_DIR}" "${LOCAL}/amem/bin/python" - <<'PY'
import importlib.metadata as md
import os

import nltk

for name in ("punkt", "punkt_tab"):
    nltk.download(name, download_dir=os.environ["NLTK_DATA"], quiet=True)
from nltk.tokenize import word_tokenize

assert word_tokenize("offline check")

from mem27.baselines.amem_frozen import load_amem

for impl in ("paper", "library"):
    module, info = load_amem(impl)
    assert module.AgenticMemorySystem and info["commit"], info
    print(impl, info["commit"], info["version"])
print("chromadb", md.version("chromadb"), "litellm", md.version("litellm"), "torch", md.version("torch"))
PY

date +"%T archive"
rm -rf "${LOCAL}/uvcache" "${LOCAL}/xdg"
tar -C /tmp -cf "${SCRATCH_ROOT}/envs/amem_local.tar.part" "$(basename "${LOCAL}")"
mv "${SCRATCH_ROOT}/envs/amem_local.tar.part" "${SCRATCH_ROOT}/envs/amem_local.tar"
ls -la "${SCRATCH_ROOT}/envs/amem_local.tar"
date +"%T done"
echo "A-Mem environment archive built OK"
