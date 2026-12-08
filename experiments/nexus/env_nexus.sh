# Source in every job:  source "$MEM27_BASE/nexus/env_nexus.sh"   (site values: site.env.example)
# Layout on Nexus (all under $MEM27_BASE, nothing in the 30 GB home):
#   $B/repo     clone of GokuHashira/scalable-agent-memory, branch gkdev (contains vgdev)
#   $B/vgdev    git worktree of vgdev (V's pushed code, untouched)
#   $B/envs     conda envs: vllm (serving + mem27 pipeline + eval), memsys (Mem0), amem (A-Mem)
#   $B/hf       Hugging Face cache (models + LongMemEval)
#   $B/data     converted datasets (repo/data/<name> are symlinks here)
#   $B/runs     run directories (repo/runs is a symlink here)
#   $B/logs     Slurm logs
export B=${MEM27_BASE:?set MEM27_BASE (see site.env.example)}
export REPO=$B/repo
export HF_HOME=$B/hf
export HUGGINGFACE_HUB_CACHE=$B/hf/hub
export HF_HUB_ENABLE_HF_TRANSFER=0
export XDG_CACHE_HOME=$B/tools/cache/xdg
export PIP_CACHE_DIR=$B/tools/cache/pip
export UV_CACHE_DIR=$B/tools/cache/uv
export TORCH_HOME=$B/tools/cache/torch
export TIKTOKEN_ENCODINGS_BASE=$B/tools/tiktoken
export TIKTOKEN_CACHE_DIR=$B/tools/cache/tiktoken
export FASTEMBED_CACHE_PATH=$B/tools/cache/fastembed
export LITELLM_LOCAL_MODEL_COST_MAP=True
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO/src:$REPO${PYTHONPATH:+:$PYTHONPATH}"
export CONDA_BASE=${CONDA_BASE:?set CONDA_BASE (see site.env.example)}
PY_MAIN=$B/envs/vllm/bin/python
PY_MEMSYS=$B/envs/memsys/bin/python
PY_AMEM=$B/envs/amem/bin/python
export PY_MAIN PY_MEMSYS PY_AMEM
export AMEM_PAPER_SRC=$B/envs/amem/amem_paper

# Frozen setup (team plan, Nov 30)
export M_EMBED=Qwen/Qwen3-Embedding-0.6B
export M_READER=Qwen/Qwen3-8B
export M_JUDGE=openai/gpt-oss-20b

stamp() { echo "$(date '+%F %T') [$(hostname -s) job=${SLURM_JOB_ID:-none}] $*"; }

# embedding batch for V's EmbCache (Qwen3 inputs up to 2,048 tokens; 256 OOMs on 16-24 GB cards)
export MEM27_EMB_BATCH=16
