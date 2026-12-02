import os, time
os.environ.setdefault("HF_HOME", "/fs/gamma-projects/audio/kajayaku/agents/.cache/hf")
from mem0 import Memory
cfg = {
  "llm": {"provider": "vllm", "config": {
      "model": "openai/gpt-oss-20b",
      "vllm_base_url": "http://localhost:8000/v1", "api_key": "vllm-api-key",
      "temperature": 0.0, "max_tokens": 512}},
  "embedder": {"provider": "huggingface", "config": {"model": "Qwen/Qwen3-Embedding-0.6B"}},
  "history_db_path": "/fs/gamma-projects/audio/kajayaku/agents/.tmp/k3_mem0_history.db",
  "vector_store": {"provider": "faiss", "config": {"path": "/tmp/k3_mem0_faiss", "collection_name": "k3", "embedding_model_dims": 1024}},
}
t0 = time.time()
m = Memory.from_config(cfg)
print("Memory built in %.1fs" % (time.time()-t0))
t1 = time.time()
r = m.add("Kaousheik is running the LongMemEval_M experiments on gammagpu13 with gpt-oss-20b.", user_id="k")
print("add() -> %s  (%.1fs)" % (r, time.time()-t1))
t2 = time.time()
res = m.search("Which GPU node is Kaousheik using?", filters={"user_id":"k"})
print("search() -> %.1fs" % (time.time()-t2))
for h in (res.get("results") or res if isinstance(res, dict) else res)[:3]:
    print("  hit:", (h.get("memory") if isinstance(h, dict) else h))
print("K3_LIVE_OK")
