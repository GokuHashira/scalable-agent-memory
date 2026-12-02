import os,json,time,sys
os.environ["HF_HOME"]="/fs/gamma-projects/audio/kajayaku/agents/.cache/hf"
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
from mem0 import Memory
AG="/fs/gamma-projects/audio/kajayaku/agents"; MODEL=os.environ.get("MEM0_MODEL","Qwen/Qwen2.5-7B-Instruct")
BASE=os.environ.get("MEM0_BASE","http://localhost:8000/v1")
cli=OpenAI(base_url=BASE,api_key="x")
N=int(sys.argv[1]) if len(sys.argv)>1 else 10
raw={q["question_id"]:q for q in json.load(open(AG+"/data/raw/longmemeval_s.json"))}
qs=[json.loads(l) for l in open(AG+"/data/lme_s_v/questions.jsonl")]
if os.environ.get("MEM0_QIDS"):
    keep=set(json.load(open(os.environ["MEM0_QIDS"]))); qs=[q for q in qs if q["question_id"] in keep]
else:
    qs=qs[:N]
def mem0_cfg(hid):
    return {"llm":{"provider":"vllm","config":{"model":MODEL,"vllm_base_url":BASE,"api_key":"x","temperature":0.0,"max_tokens":512}},
      "embedder":{"provider":"huggingface","config":{"model":"BAAI/bge-base-en-v1.5"}},
      "vector_store":{"provider":"faiss","config":{"path":f"/fs/gamma-projects/audio/kajayaku/agents/.tmp/mem0_{hid}","collection_name":"m","embedding_model_dims":768}},
      "history_db_path":f"/fs/gamma-projects/audio/kajayaku/agents/.tmp/mem0hist_{hid}.db"}
def chat(sysp,usr,mt=400):
    try:
        eb={"reasoning_effort":"low"} if "gpt-oss" in MODEL else {}
        r=cli.chat.completions.create(model=MODEL,messages=[{"role":"system","content":sysp},{"role":"user","content":usr}],temperature=0.0,max_tokens=mt,extra_body=eb); return r.choices[0].message.content or ""
    except Exception as e: return ""
def one(q):
    qid=q["question_id"]; r=raw[qid]; t0=time.time(); calls=0
    m=Memory.from_config(mem0_cfg(qid))
    # ingest: one add per session (batched messages) -> fewer LLM calls than per-turn
    for sid,sess in zip(r["haystack_session_ids"],r["haystack_sessions"]):
        turns=[{"role":("user" if t.get("role") in ("user","User") else "assistant"),"content":(t.get("content","") or "")[:500]} for t in sess]
        for c in range(0,len(turns),6):
            try: m.add(turns[c:c+6],user_id=qid); calls+=1
            except Exception: pass
    hits=m.search(q["question"],filters={"user_id":qid},limit=20)
    mems=[h.get("memory","") for h in (hits.get("results") or [])][:20]
    ctx="\n".join(f"- {x}" for x in mems) or "(no memory)"
    ans=chat("Answer using ONLY these memories. End with 'Final answer: <answer>'.",f"Memories:\n{ctx}\nQuestion: {q['question']}\n")
    ans=ans.split("Final answer:")[-1].strip()[:300]
    jv=chat("Grade. Output CORRECT or WRONG on the last line.",f"Question: {q['question']}\nGold: {q['answer']}\nAnswer: {ans}\nSame meaning?",256)
    corr=1 if jv.strip().upper().endswith("CORRECT") or ("CORRECT" in jv.upper() and "WRONG" not in jv.upper()) else 0
    return {"question_id":qid,"answer":ans,"correct":corr,"ingest_adds":len(r['haystack_session_ids']),"sec":round(time.time()-t0,1)}
print(f"Mem0 memory-system eval on {len(qs)} V questions (frozen: gpt-oss writer + Qwen embedder)",flush=True)
out=[]
with ThreadPoolExecutor(max_workers=int(os.environ.get("MEM0_CONC","4"))) as ex:
    for i,r in enumerate(ex.map(one,qs)):
        out.append(r); print(f"  [{i+1}/{len(qs)}] {r['question_id']} correct={r['correct']} adds={r['ingest_adds']} {r['sec']}s",flush=True)
acc=sum(x["correct"] for x in out)/len(out)
print(f"MEM0_QA={acc:.3f} (n={len(out)}, mean adds/history={sum(x['ingest_adds'] for x in out)/len(out):.0f})")
json.dump({"system":"Mem0","n":len(out),"qa_accuracy":round(acc,3),"data":"V data/lme_s_v","writer":MODEL,"embed":"bge-base-en-v1.5","mean_adds_per_history":round(sum(x['ingest_adds'] for x in out)/len(out))},open(AG+"/runs/analysis/mem0_qwen25_qa.json","w"),indent=2)
