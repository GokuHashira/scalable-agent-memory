"""K8 (scoped): LongMemEval_M simple-plans leg on REAL M data (prefix of the 2.7GB HF
file, brace-parsed into complete histories). BM25@20 + served Qwen3-8B reader QA, no
memory writer (those need ~35 GPU-h/history). Shows the cheap baseline + that M retrieval
is even harder than S (histories ~5000 turns). Run via srun on the compute node."""
import json, os, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from rank_bm25 import BM25Okapi

AG = "/fs/gamma-projects/audio/kajayaku/agents"
BASE = os.environ.get("LC_BASE", "http://localhost:8000/v1")
MODEL = os.environ.get("LC_MODEL", "Qwen/Qwen3-8B")
K = 20
CONC = int(os.environ.get("LC_CONC", "16"))
OUT = f"{AG}/runs/analysis/k8_lme_m_simpleplan.json"


def brace_objs(path):
    raw = open(path, "rb").read().decode("utf-8", "ignore")
    i = raw.find("[") + 1
    depth = 0; start = None; instr = False; esc = False; out = []
    for j in range(i, len(raw)):
        c = raw[j]
        if esc: esc = False; continue
        if c == "\\": esc = True; continue
        if c == '"': instr = not instr; continue
        if instr: continue
        if c == "{":
            if depth == 0: start = j
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: out.append(raw[start:j + 1])
    recs = []
    for o in out:
        try: recs.append(json.loads(o))
        except Exception: pass
    return recs


def chat(sys_p, user_p, mx):
    payload = {"model": MODEL, "messages": [{"role": "system", "content": sys_p},
               {"role": "user", "content": user_p}], "temperature": 0.0,
               "max_tokens": max(mx, 64), "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(BASE + "/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer sk-local"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                c = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return re.sub(r"<think>.*?</think>", "", c, flags=re.S).strip()
        except Exception:
            continue
    return ""


def judge_correct(raw):
    t = (raw or "").strip().lower()
    if re.search(r"\b(incorrect|not\s+correct|wrong)\b", t): return 0
    return 1 if re.search(r"\bcorrect\b", t) else 0


def tok(s): return re.findall(r"[a-z0-9]+", s.lower())


recs = brace_objs(f"{AG}/_external/lme_m_raw/m_prefix.json")
print(f"parsed {len(recs)} complete M histories from prefix", flush=True)

cache = {}
tasks = []
for ri, r in enumerate(recs):
    if not r.get("answer") or r.get("answer_type") == "abstention":
        pass
    sessions = r["haystack_sessions"]; sids = r["haystack_session_ids"]
    texts, turn_sid = [], []
    for si, sess in enumerate(sessions):
        sid = sids[si] if si < len(sids) else str(si)
        for t in sess:
            texts.append(f"{t.get('role','')}: {t.get('content','')}")
            turn_sid.append(sid)
    bm = BM25Okapi([tok(t) for t in texts])
    gold_sids = {s.replace("answer_", "") for s in r.get("answer_session_ids", [])}
    cache[ri] = (bm, texts, turn_sid, gold_sids)
    tasks.append((ri, r))


def work(ri, r):
    bm, texts, turn_sid, gold_sids = cache[ri]
    scores = bm.get_scores(tok(r["question"]))
    top = sorted(range(len(texts)), key=lambda i: -scores[i])[:K]
    hit = int(any(turn_sid[i] in gold_sids for i in top)) if gold_sids else None
    ctx = "\n".join(f"- {texts[i]}" for i in top)
    up = f"Context (retrieved conversation turns):\n{ctx}\n\nQuestion: {r['question']}\nAnswer concisely:"
    pred = (chat("Answer using only the context; if absent, say you don't know.", up, 128) or "").strip()
    jp = f"Question: {r['question']}\nGold: {r['answer']}\nAnswer: {pred}\n\nCORRECT or WRONG?"
    return r.get("question_type"), judge_correct(chat("Reply exactly CORRECT or WRONG.", jp, 5)), hit


acc, by_type, hits = [], defaultdict(list), []
with ThreadPoolExecutor(max_workers=CONC) as ex:
    for f in as_completed([ex.submit(work, ri, r) for ri, r in tasks]):
        qt, corr, hit = f.result()
        acc.append(corr); by_type[qt].append(corr)
        if hit is not None: hits.append(hit)

out = {"dataset": "LongMemEval_M (real, HF prefix)", "retriever": "BM25@20", "reader": MODEL,
       "n": len(acc), "mean_turns_per_history": round(sum(len(cache[ri][1]) for ri in cache) / len(cache)),
       "qa_accuracy": round(sum(acc) / len(acc), 4) if acc else None,
       "gold_session_hit@20": round(sum(hits) / len(hits), 4) if hits else None,
       "per_type": {t: {"n": len(v), "qa": round(sum(v) / len(v), 4)} for t, v in sorted(by_type.items())}}
json.dump(out, open(OUT, "w"), indent=2)
print(json.dumps(out, indent=2)); print("wrote", OUT)
