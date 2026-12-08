#!/bin/bash
# One memory system on one LongMemEval_M history, writer Qwen3-8B (temperature 0) served on this task's GPU,
# embedder Qwen3-Embedding-0.6B on the same GPU.
#   t_memsys.sh <mem0|amem|allmem> <history_id>          one history (dataset data/lme_m_20_h/<id>)
#   t_memsys.sh <mem0|amem|allmem> pack <pack_name>       several histories through one server (data/lme_m_20_packs/<name>)
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
source $B/nexus/lib.sh
sys=$1 h=$2 conc=1 ds=data/lme_m_20_h/$2
if [ "$h" = pack ]; then h=$3; ds=data/lme_m_20_packs/$3; conc=$(wc -l < $ds/histories.txt); fi
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES:-0} | sed -n 1p)  # per GPU
if (( mem >= 40000 )); then
  url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.78 32768 --enable-prefix-caching)
else  # 24 GB: weights 16.4 GB, leave ~2 GB for the embedder; 20K-token context
  url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.84 20480 --enable-prefix-caching --enforce-eager)
fi
# Mem0 keeps an audit-log SQLite db in $MEM0_DIR (default ~/.mem0, shared on NFS): concurrent tasks lock each
# other out ("database is locked"). One node-local directory per task; the log does not affect the memories.
export MEM0_DIR=/tmp/$USER/mem0_${TASK_NAME:-$h}_$$
mkdir -p $MEM0_DIR
out=runs/$sys-lme_m_20/h/$h
mkdir -p $(dirname $out)
case $sys in
  mem0)   $PY_MEMSYS scripts/run_mem0_frozen.py --dataset $ds --out $out --base-url $url \
            --model Qwen/Qwen3-8B --concurrency $conc ;;
  amem)   $PY_AMEM scripts/run_amem_frozen.py --dataset $ds --out $out --base-url $url \
            --model Qwen/Qwen3-8B --impl paper --temperature 0 --concurrency $conc ;;
  allmem) $PY_MAIN scripts/run_allmem_frozen.py --dataset $ds --out $out --base-url $url \
            --model Qwen/Qwen3-8B --concurrency $conc ;;
esac
test -s $out/bundles.jsonl
