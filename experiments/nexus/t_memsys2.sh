#!/bin/bash
# One memory system over one dataset directory (one history or a pack of histories), Dec 2 follow-ups.
#   t_memsys2.sh <mem0|amem|allmem> <q8b|oss120b> <dataset_dir> <out_dir>
# Built with configs/retrieval_big.yaml (8,192 tokens / 50 results); the 2,048 / 20 bundles are re-packed later
# from the same ranking (x_merge.py). Writer temperature 0, served on this task's GPU.
source "${MEM27_BASE:?set MEM27_BASE (see site.env.example)}/nexus/env_nexus.sh"
source $B/nexus/lib.sh
sys=$1 writer=$2 ds=$3 out=$4
conc=$(wc -l < $ds/histories.txt)
mem=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i ${CUDA_VISIBLE_DEVICES%%,*} | sed -n 1p)
case $writer in
  q8b) model=Qwen/Qwen3-8B
       if (( mem >= 40000 )); then url=$(start_vllm $model $SLOT_PORT 0.78 32768 --enable-prefix-caching)
       elif (( mem < 20000 )); then  # two 16 GB A4000s: leave room on the first card for the embedder
         url=$(start_vllm $model $SLOT_PORT 0.68 16384 --enable-prefix-caching --enforce-eager --disable-custom-all-reduce)
       else url=$(start_vllm $model $SLOT_PORT 0.84 20480 --enable-prefix-caching --enforce-eager); fi ;;
  oss120b) model=openai/gpt-oss-120b
       url=$(start_vllm $model $SLOT_PORT 0.86 32768 --enable-prefix-caching) ;;
  *) echo "unknown writer $writer" >&2; exit 2 ;;
esac
# gpt-oss has returned empty text under tensor parallel on Ampere pairs: check the writer answers before building
probe=$(curl -s $url/chat/completions -H 'Content-Type: application/json' \
  -d "{\"model\": \"$model\", \"messages\": [{\"role\": \"user\", \"content\": \"Reply with the single word OK.\"}], \"max_tokens\": 300, \"temperature\": 0}" \
  | $PY_MAIN -c 'import json,sys; print((json.load(sys.stdin)["choices"][0]["message"].get("content") or "").strip())' 2>/dev/null)
stamp "writer probe: '${probe:0:40}'"
[ -n "$probe" ] || { echo "writer returned empty text; retry on another GPU" >&2; exit 3; }
export MEM0_DIR=/tmp/$USER/mem0_${TASK_NAME:-x}_$$
mkdir -p $MEM0_DIR $(dirname $out)
rm -rf $out   # a pre-empted attempt restarts from zero
cfg=configs/retrieval_big.yaml
case $sys in
  mem0)   $PY_MEMSYS scripts/run_mem0_frozen.py --dataset $ds --out $out --base-url $url --model $model \
            --config $cfg --concurrency $conc ;;
  amem)   $PY_AMEM scripts/run_amem_frozen.py --dataset $ds --out $out --base-url $url --model $model \
            --config $cfg --impl paper --temperature 0 --concurrency $conc ;;
  allmem) $PY_MAIN scripts/run_allmem_frozen.py --dataset $ds --out $out --base-url $url --model $model \
            --config $cfg --concurrency $conc ;;
esac
test -s $out/bundles.jsonl
