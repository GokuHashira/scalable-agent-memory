#!/bin/bash
#SBATCH --job-name=m27v_fetch2
#SBATCH --account=vulcan-jbhuang
#SBATCH --partition=vulcan-cpu
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/fs/nexus-projects/megascenesdata/mem27_v/logs/%x-%j.out
# Dec 2 follow-ups: gpt-oss-120b (stronger writer, X2) goes to genwildsplat and is linked into the HF cache;
# bge-reranker-v2-m3 (no-LLM reranker, X5) is small and goes straight into the cache.
set -euo pipefail
source /fs/nexus-projects/megascenesdata/mem27_v/nexus/env_nexus.sh
T=$B/tools/fetchenv
BIG=/fs/nexus-projects/genwildsplat/vinayakg/mem27_v/hf
mkdir -p $BIG/hub
HF_HOME=$BIG $T/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
p = snapshot_download("openai/gpt-oss-120b",
                      allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "LICENSE", "USAGE_POLICY"])
print("model openai/gpt-oss-120b", p, flush=True)
EOF
ln -sfn $BIG/hub/models--openai--gpt-oss-120b $HF_HOME/hub/models--openai--gpt-oss-120b
$T/bin/python - <<'EOF'
from huggingface_hub import snapshot_download
print("model", snapshot_download("BAAI/bge-reranker-v2-m3"), flush=True)
EOF
echo FETCH2_DONE
