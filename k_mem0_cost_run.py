import os, time, json, itertools
os.environ.setdefault("HF_HOME", "/fs/gamma-projects/audio/kajayaku/agents/.cache/hf")
from mem0 import Memory

# --- counters (the 5 headline-table counters) ---
C = {"llm_calls":0,"prompt_tok":0,"compl_tok":0,"embed_calls":0,"embed_texts":0}

cfg = {
  "llm": {"provider":"vllm","config":{"model":"openai/gpt-oss-20b",
      "vllm_base_url":"http://localhost:8000/v1","api_key":"vllm-api-key",
      "temperature":0.0,"max_tokens":1024}},
  "embedder": {"provider":"huggingface","config":{"model":"Qwen/Qwen3-Embedding-0.6B"}},
  "history_db_path":"/fs/gamma-projects/audio/kajayaku/agents/.tmp/kmem0_hist.db",
  "vector_store":{"provider":"faiss","config":{"path":"/fs/gamma-projects/audio/kajayaku/agents/.tmp/kmem0_faiss","collection_name":"kcost","embedding_model_dims":1024}},
}
m = Memory.from_config(cfg)

# instrument the LLM client (count calls + tokens from usage)
_llm = m.llm
_orig = _llm.client.chat.completions.create
def _wrap(*a, **k):
    r = _orig(*a, **k)
    C["llm_calls"] += 1
    u = getattr(r, "usage", None)
    if u: C["prompt_tok"] += u.prompt_tokens or 0; C["compl_tok"] += u.completion_tokens or 0
    return r
_llm.client.chat.completions.create = _wrap
# instrument the embedder
_emb = m.embedding_model
_oe = _emb.embed
def _we(text, *a, **k):
    C["embed_calls"] += 1; C["embed_texts"] += (len(text) if isinstance(text,list) else 1)
    return _oe(text, *a, **k)
_emb.embed = _we

# load one real history (first with >=40 turns) from K's data
notes = {}
for line in open("data/lme_s_k/notes.jsonl"):
    d = json.loads(line); notes.setdefault(d["history_id"], []).append(d)
hid, turns = next((h,t) for h,t in notes.items() if len(t) >= 40)
turns = sorted(turns, key=lambda n: n["turn_idx"])[:40]   # first 40 turns
print(f"history {hid}: ingesting {len(turns)} turns via Mem0.add()")

t0 = time.time(); per_turn = []
for i, n in enumerate(turns):
    b = dict(C); ts = time.time()
    m.add(f"{n['role']}: {n['text']}", user_id=hid)
    per_turn.append({"llm":C["llm_calls"]-b["llm_calls"],
                     "tok":(C["prompt_tok"]+C["compl_tok"])-(b["prompt_tok"]+b["compl_tok"]),
                     "emb":C["embed_calls"]-b["embed_calls"], "s":round(time.time()-ts,2)})
    if (i+1)%10==0: print(f"  {i+1}/{len(turns)}  cum {C['llm_calls']} calls, {time.time()-t0:.0f}s")
wall = time.time()-t0
nt = len(turns)
out = {"history": hid, "n_turns": nt, "wall_s": round(wall,1),
  "per_turn_mean": {
    "llm_calls": round(C["llm_calls"]/nt,2),
    "llm_tokens": round((C["prompt_tok"]+C["compl_tok"])/nt,1),
    "embedding_calls": round(C["embed_calls"]/nt,2),
    "embedding_texts": round(C["embed_texts"]/nt,1),
    "seconds": round(wall/nt,2)},
  "totals": C}
json.dump(out, open("runs/analysis/mem0_cost_profile.json","w"), indent=2)
print("COST_PROFILE", json.dumps(out["per_turn_mean"]))
print("K_MEM0_COST_OK")
