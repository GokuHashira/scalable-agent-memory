#!/bin/bash
# Test the node-local vLLM environment on a compute node, and enable it for jobs if it works.
#   srun --account=YOUR_SLURM_ACCOUNT --partition=standard --nodes=1 --ntasks=1 --cpus-per-task=4 --mem=16G \
#        --time=00:30:00 bash scripts/slurm/test_local_env_cpu.sh
# Unpacks ${SCRATCH_ROOT}/envs/vllm_local.tar to /tmp, times the unpack and the vLLM import, repeats the checks
# of test_llm_cpu.sh against the local copy (MoE extension, harmony vocabulary, both tokenizers), and only then
# creates ${SCRATCH_ROOT}/envs/vllm_local.ok, which is what serve_llms.sh looks for.

set -euo pipefail
source "$(pwd)/scripts/slurm/zaratan_env.sh"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "host=$(hostname) account=${SLURM_JOB_ACCOUNT:-unset} partition=${SLURM_JOB_PARTITION:-unset}"
df -h /tmp | tail -1
rm -f "${SCRATCH_ROOT}/envs/vllm_local.ok"

source scripts/slurm/serve_llms.sh
touch "${SCRATCH_ROOT}/envs/vllm_local.ok.testing"
date +"%T unpack"
LOCAL=/tmp/${USER}_mem27env
rm -rf "${LOCAL}"
time tar -C /tmp -xf "${SCRATCH_ROOT}/envs/vllm_local.tar"
touch "${LOCAL}/.unpacked"
du -sh "${LOCAL}" | cut -f1
PY="${LOCAL}/vllm/bin/python"
date +"%T first import"
time "${PY}" -c "import vllm, torch, transformers; print('vllm', vllm.__version__, 'torch', torch.__version__, 'transformers', transformers.__version__)"
date +"%T second import"
time "${PY}" -c "import vllm._moe_C; print('vllm MoE extension ok')"
"${PY}" -c "import openai_harmony as h; print('harmony encoding ok:', h.load_harmony_encoding(h.HarmonyEncodingName.HARMONY_GPT_OSS).name)"
for NAME in "${READER_NAME}" "${JUDGE_NAME}"; do
  "${PY}" - "$(_snapshot "${NAME}")" "${NAME}" <<'PYEOF'
import sys

from vllm.transformers_utils.tokenizer import get_tokenizer

tok = get_tokenizer(sys.argv[1])
ids = tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=True, add_generation_prompt=True)
print(f"tokenizer ok: {sys.argv[2]} ({type(tok).__name__}, chat template -> {len(ids)} tokens)")
PYEOF
done
test -x "${LOCAL}/vllm/bin/vllm"
rm -f "${SCRATCH_ROOT}/envs/vllm_local.ok.testing"
touch "${SCRATCH_ROOT}/envs/vllm_local.ok"
rm -rf "${LOCAL}" "/tmp/${USER}_mem27env.lock"
date +"%T done"
echo "local environment test finished OK; enabled for jobs"
