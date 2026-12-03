#!/bin/bash
# Pre-submission test for the LLM job scripts, on a standard node (no GPU, so no model is loaded):
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G \
#        --time=00:30:00 bash scripts/slurm/test_llm_cpu.sh
# Checks everything that can fail before a GPU is involved: the environments activate, vLLM imports, the
# cached model snapshots resolve, the smoke client imports and builds its prompts.

set -euo pipefail
source "$(pwd)/scripts/slurm/zaratan_env.sh"
eval "$(micromamba shell hook --shell bash)"
export MAMBA_ROOT_PREFIX=${SCRATCH_ROOT}/micromamba
micromamba activate "${SCRATCH_ROOT}/envs/mem27"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 UV_NO_SYNC=1
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"

bash -n scripts/slurm/llm_smoke_gpu.sbatch
source scripts/slurm/serve_llms.sh
for NAME in "${READER_NAME}" "${JUDGE_NAME}"; do
  SNAP=$(_snapshot "${NAME}")
  test -f "${SNAP}/config.json"
  echo "snapshot ok: ${NAME} -> ${SNAP}"
done
date +"%T vllm import"
"${VLLM_ENV}/bin/python" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
# `vllm serve` (even --help) needs a GPU to infer its device type, so the serve command itself is first
# exercised by llm_smoke_gpu.sbatch; here we only check that the entry point exists.
test -x "${VLLM_ENV}/bin/vllm"
echo "vllm entry point ok"
# gpt-oss-20b needs vLLM's mixture-of-experts extension, which only loads on glibc 2.28 after the patch in
# scripts/slurm/patch_glibc_verneed.py (Nov 29: the unpatched wheel failed at engine start on the GPU).
"${VLLM_ENV}/bin/python" -c "import vllm._moe_C; print('vllm MoE extension ok')"
# The server loads each model's tokenizer through vLLM before it touches the GPU; a vLLM / transformers
# version mismatch fails exactly here (Nov 29: transformers 5.x with vLLM 0.11.0), so check it on CPU.
date +"%T vllm tokenizers"
for NAME in "${READER_NAME}" "${JUDGE_NAME}"; do
  "${VLLM_ENV}/bin/python" - "$(_snapshot "${NAME}")" "${NAME}" <<'PY'
import sys

from vllm.transformers_utils.tokenizer import get_tokenizer

tok = get_tokenizer(sys.argv[1])
ids = tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=True, add_generation_prompt=True)
print(f"tokenizer ok: {sys.argv[2]} ({type(tok).__name__}, chat template -> {len(ids)} tokens)")
PY
done
# gpt-oss needs the harmony vocabulary from local files (no internet on compute nodes; Nov 29: the server
# loaded the model and then died on this download).
"${VLLM_ENV}/bin/python" -c "import openai_harmony as h; print('harmony encoding ok:', h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS).name)"
date +"%T client"
uv run --no-sync python - <<'PY'
import sys
sys.path.insert(0, "scripts")
from pathlib import Path

import llm_smoke
from mem27.eval.judge import extra_body_for

prompts = llm_smoke.long_prompts(Path("data/locomo/notes.jsonl"), 3, 2000)
print("long prompts built:", len(prompts), "chars", [len(p) for p in prompts])
print("extra bodies:", extra_body_for("Qwen/Qwen3-8B"), extra_body_for("openai/gpt-oss-20b"))
PY
date +"%T done"
echo "LLM CPU test finished OK"
