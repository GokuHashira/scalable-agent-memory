import json, time
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
AG="/fs/gamma-projects/audio/kajayaku/agents"; MODEL="openai/gpt-oss-20b"
cli=OpenAI(base_url="http://localhost:8001/v1", api_key="x")
gold={q["question_id"]:q for q in (json.loads(l) for l in open(AG+"/data/lme_s_v/questions.jsonl"))}
rows=[json.loads(l) for l in open(AG+"/runs/analysis/allmem_frozen_answers.jsonl")]
def rj(x):
    q=gold[x["question_id"]]
    try:
        r=cli.chat.completions.create(model=MODEL,max_tokens=256,temperature=0.0,extra_body={"reasoning_effort":"low"},
          messages=[{"role":"system","content":"Grade the answer. Output exactly CORRECT or WRONG on the last line."},
          {"role":"user","content":f"Question: {q['question']}\nGold: {q['answer']}\nModel answer: {x['answer']}\nSame meaning as gold?"}])
        v=r.choices[0].message.content or ""
        x["correct"]=1 if v.strip().upper().endswith("CORRECT") or ("CORRECT" in v.upper() and "WRONG" not in v.upper()) else 0
    except Exception: x["correct"]=0
    return x
with ThreadPoolExecutor(max_workers=8) as ex: out=list(ex.map(rj,rows))
acc=sum(x["correct"] for x in out)/len(out)
print(f"All-Mem (frozen: Qwen3 embed + gpt-oss writer) re-judged QA on {len(out)} V questions: {acc:.3f}")
for x in out[:5]: print(f"  {x['question_id']}: correct={x['correct']} ans={x['answer'][:50]!r}")
json.dump({'system':'All-Mem (K reimpl, frozen setup)','n':len(out),'qa_accuracy':round(acc,3),
  'data':'V data/lme_s_v','embed':'Qwen3-Embedding-0.6B','writer':'gpt-oss-20b','mean_llm_calls_per_history':49.1},
  open(AG+'/runs/analysis/allmem_frozen_qa.json','w'),indent=2)
