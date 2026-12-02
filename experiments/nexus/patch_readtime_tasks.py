"""Insert an embed-only phase (before the vLLM server starts) into queued 55_readtime_* task files."""
import re
import sys
from pathlib import Path

for f in sys.argv[1:]:
    p = Path(f)
    s = p.read_text()
    if "--embed-only" in s:
        continue
    m = re.search(r"novel_readtime\.py --data (\S+) --endpoint \S+ --emb (\S+) --query-prefix", s)
    if not m:
        print("no match", f)
        continue
    qp = ("QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open(\"configs/retrieval.yaml\"))"
          "[\"encoder\"][\"query_prefix\"], end=\"\")')\n")
    emb = (f"{qp}$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/novel_readtime.py --data {m.group(1)} "
           f"--emb {m.group(2)} --query-prefix \"$QP\" --embed-only\n")
    i = s.index("url=$(start_vllm")
    p.write_text(s[:i] + emb + s[i:])
    print("patched", f)
