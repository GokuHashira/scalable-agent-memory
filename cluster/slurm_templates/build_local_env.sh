#!/bin/bash
# Build the self-contained vLLM environment that GPU jobs unpack onto node-local disk (run on the login node).
#
# Why: importing vLLM from the scratch filesystem opens thousands of small files; on Nov 29 that took 12-14
# minutes per process (about 0.4 s per file), twice per model. A single archive is read in one sequential pass,
# and imports from local disk take seconds.
#
# What it does: installs a standalone Python and vLLM under /tmp/${USER}_mem27env (the same absolute path the
# jobs unpack to, because virtual environments are not relocatable), applies the two fixes Zaratan needs
# (transformers < 5; the glibc patch for vLLM's _moe_C extension), checks the imports, and writes
# ${SCRATCH_ROOT}/envs/vllm_local.tar. serve_llms.sh uses the archive once ${SCRATCH_ROOT}/envs/vllm_local.ok
# exists, which scripts/slurm/test_local_env_cpu.sh creates after a successful test on a compute node.
#
#   bash scripts/slurm/build_local_env.sh        # about 10-20 minutes; rerun to rebuild from scratch

set -euo pipefail
SCRATCH_ROOT=${SCRATCH_ROOT:?set SCRATCH_ROOT to your project directory}
LOCAL=/tmp/${USER}_mem27env
UV=${SCRATCH_ROOT}/envs/mem27/bin/uv
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

rm -rf "${LOCAL}" "${SCRATCH_ROOT}/envs/vllm_local.ok"
mkdir -p "${LOCAL}"
# Everything uv touches stays on local disk; small thread pools because the login node caps processes per user.
export UV_CACHE_DIR=${LOCAL}/uvcache UV_PYTHON_INSTALL_DIR=${LOCAL}/uvpy XDG_CACHE_HOME=${LOCAL}/xdg TMPDIR=${LOCAL}
export UV_CONCURRENT_DOWNLOADS=4 UV_CONCURRENT_INSTALLS=2 UV_CONCURRENT_BUILDS=1 RAYON_NUM_THREADS=2
export TOKIO_WORKER_THREADS=2 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed

date +"%T python"
"${UV}" python install --no-bin 3.12
"${UV}" venv "${LOCAL}/vllm" --python 3.12
date +"%T packages"
"${UV}" pip install --python "${LOCAL}/vllm/bin/python" "vllm==0.11.0" "transformers>=4.56,<5" patchelf
date +"%T glibc patch"
SO=$(ls "${LOCAL}"/vllm/lib/python3.12/site-packages/vllm/_moe_C.abi3.so)
"${LOCAL}/vllm/bin/patchelf" --clear-symbol-version log2 "${SO}"
"${LOCAL}/vllm/bin/python" "${HERE}/patch_glibc_verneed.py" "${SO}"

date +"%T checks"
export TIKTOKEN_ENCODINGS_BASE=${SCRATCH_ROOT}/.cache/tiktoken_encodings
"${LOCAL}/vllm/bin/python" - <<'PY'
import importlib.metadata as md
import sys

import openai_harmony as h
import vllm._moe_C  # noqa: F401 - must load on glibc 2.28

print("python", sys.version.split()[0], "at", sys.prefix)
print("vllm", md.version("vllm"), "torch", md.version("torch"), "transformers", md.version("transformers"))
print("harmony", h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS).name)
PY

date +"%T archive"
rm -rf "${LOCAL}/uvcache" "${LOCAL}/xdg"
tar -C /tmp -cf "${SCRATCH_ROOT}/envs/vllm_local.tar.part" "$(basename "${LOCAL}")"
mv "${SCRATCH_ROOT}/envs/vllm_local.tar.part" "${SCRATCH_ROOT}/envs/vllm_local.tar"
ls -la "${SCRATCH_ROOT}/envs/vllm_local.tar"
date +"%T done"
echo "local environment archive built OK"
