import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
AG="/fs/gamma-projects/audio/kajayaku/agents"
MODEL="openai/gpt-oss-20b"
cli=OpenAI(base_url="http://localhost:8000/v1", api_key="x")
READER=open(AG+"/_external/vgdev_reader.txt").read() if os.path.exists(AG+"/_external/vgdev_reader.txt") else \
 "Answer the question using ONLY the excerpts from the user's past chats. Extract relevant facts (note session dates), reason step by step, use the most recent value if a fact changed. If the info is not present, say it is not available. End with 'Final answer: <answer>'."
PLANS=["bm25","dense","hybrid","summary_first","one_hop","bounded"]
N=int(sys.argv[1]) if len(sys.argv)>1 else 100
qs=[json.loads(l) for l in open(AG+"/data/lme_s_v/questions.jsonl")][:N]
gold={q["question_id"]:q for q in qs}
def chat(sys_p,usr,mt=400):
    for _ in range(3):
        try:
            r=cli.chat.completions.create(model=MODEL,messages=[{"role":"system","content":sys_p},{"role":"user","content":usr}],temperature=0.0,max_tokens=mt,extra_body={"reasoning_effort":"low"})
            return r.choices[0].message.content or ""
        except Exception as e: time.sleep(2)
    return ""
def judge(q,ans):
    g=gold[q]["answer"]
    v=chat("You grade answers. Reply with only 'yes' or 'no'.",
           "X",10)
    return 1 if "yes" in v.lower() else 0, v
def one(args):
    plan,qid,b=args
    ctx="\n".join(f"- {p}" for p in (b.get("passages") or [])[:20]) or "(no evidence)"
    ans=chat(READER, f"Excerpts:\n{ctx}\n\nQuestion: {gold[qid]['question']}\nToday: {gold[qid].get('question_date','')}\n")
    ans=ans.split("Final answer:")[-1].strip()[:400] if "Final answer:" in ans else ans.strip()[:400]
    c,raw=judge(qid,ans)
    return {"question_id":qid,"plan":f"ref:{PLANS.index(plan)}".replace("ref:","ref:p"),"answer":ans,"judge":{"correct":c,"judge_model":MODEL,"raw":raw}}
tasks=[]
for pi,plan in enumerate(PLANS):
    bs={json.loads(l)["question_id"]:json.loads(l) for l in open(f"{AG}/_external/gkdev/runs/{plan}-lme_s_v-seed0-warm/bundles.jsonl")}
    for q in qs:
        if q["question_id"] in bs: tasks.append((plan,q["question_id"],bs[q["question_id"]]))
print(f"{len(tasks)} (q,plan) tasks over {len(qs)} questions",flush=True)
t0=time.time(); out=[]
with ThreadPoolExecutor(max_workers=16) as ex:
    for i,r in enumerate(ex.map(one,tasks)):
        out.append(r)
        if (i+1)%100==0: print(f"  {i+1}/{len(tasks)} ({time.time()-t0:.0f}s)",flush=True)
with open(f"{AG}/runs/analysis/answers_vgreal_qa.jsonl","w") as f:
    for r in out: f.write(json.dumps(r)+"\n")
print("wrote answers_vgreal_qa.jsonl", len(out), f"in {time.time()-t0:.0f}s")
