#!/bin/bash
#SBATCH --job-name=m27v_envs
#SBATCH --account=vulcan-jbhuang
#SBATCH --partition=vulcan-cpu
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/nexus-projects/megascenesdata/mem27_v/logs/%x-%j.out
# Builds the three Python environments. Each is a conda prefix with Python 3.12; packages come from PyPI via uv.
set -euo pipefail
source /fs/nexus-projects/megascenesdata/mem27_v/nexus/env_nexus.sh
mkdir -p "$PIP_CACHE_DIR" "$UV_CACHE_DIR"
export UV_LINK_MODE=copy UV_HTTP_TIMEOUT=600

mk() {  # mk <name>
  local p=$B/envs/$1
  # plain venv on the Miniconda 3.12 interpreter (parallel `conda create` races on the shared pkgs cache)
  [ -x "$p/bin/python" ] || "$CONDA_BASE/bin/python3" -m venv "$p"
  "$p/bin/python" -m pip install -q --upgrade pip uv
}

build_vllm() {
  mk vllm
  local p=$B/envs/vllm
  "$p/bin/python" -m uv pip install --python "$p/bin/python" "vllm==0.11.0" "transformers>=4.56,<5" \
      "sentence-transformers>=3.0" "faiss-cpu>=1.8" "rank-bm25>=0.2.2" "tiktoken>=0.7" "pyyaml>=6.0" \
      "openai>=1.40" "ijson>=3.2" "scikit-learn>=1.4" "scipy>=1.11" "pytest>=8.0" "huggingface_hub[cli]" "numpy"
  "$p/bin/python" -m uv pip install --python "$p/bin/python" --no-deps -e "$REPO"
  stamp "vllm env OK: $("$p/bin/python" -c 'import vllm, torch, transformers; print(vllm.__version__, torch.__version__, transformers.__version__)')"
}

build_memsys() {
  mk memsys
  local p=$B/envs/memsys
  "$p/bin/python" -m uv pip install --python "$p/bin/python" -r "$REPO/requirements-memsys.txt"
  stamp "memsys env OK: $("$p/bin/python" -c 'import mem0, qdrant_client, sentence_transformers; print("mem0", mem0.__version__ if hasattr(mem0, "__version__") else "?")')"
}

build_amem() {
  mk amem
  local p=$B/envs/amem
  "$p/bin/python" -m uv pip install --python "$p/bin/python" -r "$REPO/requirements-amem.txt"
  if [ ! -f "$p/amem_paper/memory_layer.py" ]; then
    rm -rf "$p/amem_paper"
    git clone -q https://github.com/WujiangXu/AgenticMemory.git "$p/amem_paper"
    git -C "$p/amem_paper" checkout -q f9a173dec325d84fcc97e7828775c7b241c33466
  fi
  stamp "amem env OK: $("$p/bin/python" -c 'import agentic_memory, chromadb; print("ok")'), paper code $(ls "$p/amem_paper/memory_layer.py")"
}

stamp "start"
build_vllm   > "$B/logs/env_vllm.log"   2>&1 & a=$!
build_memsys > "$B/logs/env_memsys.log" 2>&1 & b=$!
build_amem   > "$B/logs/env_amem.log"   2>&1 & c=$!
rc=0
wait $a || { echo "vllm env FAILED (logs/env_vllm.log)"; rc=1; }
wait $b || { echo "memsys env FAILED (logs/env_memsys.log)"; rc=1; }
wait $c || { echo "amem env FAILED (logs/env_amem.log)"; rc=1; }
tail -n 2 "$B"/logs/env_*.log
du -sh "$B"/envs/* || true
stamp "done rc=$rc"
exit $rc
