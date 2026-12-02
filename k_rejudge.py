import json, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
AG="/fs/gamma-projects/audio/kajayaku/agents"; MODEL="openai/gpt-oss-20b"
cli=OpenAI(base_url="http://localhost:8000/v1", api_key="x")
gold={q["question_id"]:q for q in (json.loads(l) for l in open(AG+"/data/lme_s_v/questions.jsonl"))}
rows=[json.loads(l) for l in open(AG+"/runs/analysis/answers_vgreal_qa.jsonl")]
def rejudge(x):
    q=gold[x["question_id"]]
    for _ in range(3):
        try:
            r=cli.chat.completions.create(model=MODEL,messages=[
              {"role":"system","content":"You grade answers for correctness. After reasoning, output exactly 'CORRECT' or 'WRONG' on the last line."},
              {"role":"user","content":f"Question: {q['question']}\nGold answer: {q['answer']}\nModel answer: {x['answer']}\nIs the model answer correct (same meaning as the gold)?"}],
              temperature=0.0,max_tokens=256,extra_body={"reasoning_effort":"low"})
            v=r.choices[0].message.content or ""
            x["judge"]={"correct":1 if "correct" in v.lower().split()[-5:] or v.strip().lower().endswith("correct") else (1 if "CORRECT" in v and "WRONG" not in v else 0),"judge_model":MODEL,"raw":v[-60:]}
            return x
        except Exception: time.sleep(2)
    x["judge"]={"correct":0,"judge_model":MODEL,"raw":"ERR"}; return x
t0=time.time(); out=[]
with ThreadPoolExecutor(max_workers=16) as ex:
    for i,x in enumerate(ex.map(rejudge,rows)):
        out.append(x)
        if (i+1)%200==0: print(f"  {i+1}/{len(rows)} ({time.time()-t0:.0f}s)",flush=True)
open(AG+"/runs/analysis/answers_vgreal_qa.jsonl","w").write("\n".join(json.dumps(x) for x in out)+"\n")
print("rejudged",len(out),f"in {time.time()-t0:.0f}s")
