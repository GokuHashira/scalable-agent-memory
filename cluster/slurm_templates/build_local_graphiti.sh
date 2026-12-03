#!/bin/bash
# Build the self-contained Graphiti environment that GPU jobs unpack onto node-local disk (same reason and method
# as build_local_memsys.sh: importing torch and friends from the scratch filesystem takes minutes per process).
#
# Installs requirements-graphiti.txt under /tmp/${USER}_graphitienv (the path jobs unpack to), checks the imports
# and an in-memory Relate graph, and writes ${SCRATCH_ROOT}/envs/graphiti_local.tar.
#   bash scripts/slurm/build_local_graphiti.sh        (login node: needs internet)

set -euo pipefail
SCRATCH_ROOT=${SCRATCH_ROOT:?set SCRATCH_ROOT to your project directory}
REPO=${SCRATCH_ROOT}/scalable-agent-memory
LOCAL=/tmp/${USER}_graphitienv
UV=${SCRATCH_ROOT}/envs/mem27/bin/uv

rm -rf "${LOCAL}"
mkdir -p "${LOCAL}"
trap 'rm -rf "${LOCAL}"' EXIT
export UV_CACHE_DIR=${SCRATCH_ROOT}/.cache/uv UV_PYTHON_INSTALL_DIR=${LOCAL}/uvpy XDG_CACHE_HOME=${LOCAL}/xdg TMPDIR=${LOCAL}
export UV_CONCURRENT_DOWNLOADS=2 UV_CONCURRENT_INSTALLS=1 UV_CONCURRENT_BUILDS=1 RAYON_NUM_THREADS=1
export TOKIO_WORKER_THREADS=1 UV_LINK_MODE=copy UV_PYTHON_PREFERENCE=only-managed OMP_NUM_THREADS=1

date +"%T python"
"${UV}" python install --no-bin 3.12
"${UV}" venv "${LOCAL}/graphiti" --python 3.12
date +"%T packages"
"${UV}" pip install --python "${LOCAL}/graphiti/bin/python" -r "${REPO}/requirements-graphiti.txt"

date +"%T checks"
GRAPHITI_TELEMETRY_ENABLED=false "${LOCAL}/graphiti/bin/python" - <<'PY'
import asyncio
import importlib.metadata as md

import sentence_transformers  # noqa: F401
import torch  # noqa: F401
from graphiti_core import Graphiti  # noqa: F401
from graphiti_core.driver.relate_driver import RelateDriver


async def probe():
    driver = RelateDriver(":memory:")
    await driver.execute_query("RETURN 1 AS one")
    await driver.close()

asyncio.run(probe())
print("graphiti-core", md.version("graphiti-core"), "relate-db", md.version("relate-db"), "torch", md.version("torch"))
PY

date +"%T archive"
rm -rf "${LOCAL}/xdg"
tar -C /tmp -cf "${SCRATCH_ROOT}/envs/graphiti_local.tar.part" "$(basename "${LOCAL}")"
mv "${SCRATCH_ROOT}/envs/graphiti_local.tar.part" "${SCRATCH_ROOT}/envs/graphiti_local.tar"
ls -la "${SCRATCH_ROOT}/envs/graphiti_local.tar"
date +"%T done"
echo "graphiti environment archive built OK"
