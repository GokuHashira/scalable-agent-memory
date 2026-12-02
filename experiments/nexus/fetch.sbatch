#!/bin/bash
#SBATCH --job-name=m27v_fetch
#SBATCH --account=vulcan-jbhuang
#SBATCH --partition=vulcan-cpu
#SBATCH --qos=vulcan-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=/fs/nexus-projects/megascenesdata/mem27_v/logs/%x-%j.out
# Models, LongMemEval (cleaned), LoCoMo, tiktoken encodings. Uses a throwaway venv with huggingface_hub only,
# so it can run before the big environments exist.
set -euo pipefail
source /fs/nexus-projects/megascenesdata/mem27_v/nexus/env_nexus.sh
T=$B/tools/fetchenv
[ -x $T/bin/python ] || "$CONDA_BASE/bin/python" -m venv $T
$T/bin/pip install -q "huggingface_hub>=0.25" requests

$T/bin/python - <<'EOF'
import os
from huggingface_hub import snapshot_download, hf_hub_download
B = os.environ["B"]
for repo, allow in [
    ("Qwen/Qwen3-Embedding-0.6B", None),
    ("Qwen/Qwen3-8B", None),
    # skip original/ and metal/ (the vLLM checkpoint is the top-level safetensors)
    ("openai/gpt-oss-20b", ["*.json", "*.safetensors", "*.txt", "*.jinja", "tokenizer*", "LICENSE", "USAGE_POLICY"]),
]:
    p = snapshot_download(repo, allow_patterns=allow)
    print("model", repo, p, flush=True)
raw = f"{B}/data/raw/longmemeval"
os.makedirs(raw, exist_ok=True)
for f in ["longmemeval_m_cleaned.json", "longmemeval_s_cleaned.json", "longmemeval_oracle.json"]:
    p = hf_hub_download("xiaowu0162/longmemeval-cleaned", f, repo_type="dataset", local_dir=raw)
    print("data", f, os.path.getsize(p), flush=True)
EOF

mkdir -p "$TIKTOKEN_ENCODINGS_BASE" "$B/data/raw/locomo"
for e in o200k_base cl100k_base; do
  [ -s "$TIKTOKEN_ENCODINGS_BASE/$e.tiktoken" ] || curl -fsSL -o "$TIKTOKEN_ENCODINGS_BASE/$e.tiktoken" \
    "https://openaipublic.blob.core.windows.net/encodings/$e.tiktoken"
done
[ -s "$B/data/raw/locomo/locomo10.json" ] || curl -fsSL -o "$B/data/raw/locomo/locomo10.json" \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
ls -la "$TIKTOKEN_ENCODINGS_BASE" "$B/data/raw/locomo" "$B/data/raw/longmemeval"
du -sh "$HF_HOME"
stamp "fetch done"
