"""K6 QA-level plan ablation: score each retrieval plan's bundles end-to-end with the
served reader + judge on V's lme_s_v. Reader = Qwen2.5-7B stand-in on :8000 (same basis
as the whole-history run; G can rescore from the plan bundles with the frozen reader).
Incremental per-plan writes so a GPU-wall kill keeps finished plans. Reader-free recall
is in k6_plan_ablation.py; this adds the accuracy side."""
import json, os, re, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import defaultdict
import urllib.request

AG = "/fs/gamma-projects/audio/kajayaku/agents"
BASE = os.environ.get("K6_BASE", "http://localhost:8000/v1")
MODEL = os.environ.get("K6_MODEL", "Qwen/Qwen2.5-7B-Instruct")
PLANS = os.environ.get("K6_PLANS", "dense,bm25,hybrid,bounded,one_hop,summary_first").split(",")
CONC = int(os.environ.get("K6_CONC", "24"))
OUT = os.environ.get("K6_OUT", f"{AG}/runs/analysis/k6_reader_qa.json")
NO_THINK = "qwen3" in MODEL.lower()  # Qwen3 is a reasoning model; disable thinking for a plain reader


def _strip_think(s):
    return re.sub(r"<think>.*?</think>", "", s, flags=re.S).strip()


def chat(sys_p, user_p, max_tokens):
    payload = {"model": MODEL, "messages": [
        {"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        "temperature": 0.0, "max_tokens": max_tokens}
    if NO_THINK:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        payload["max_tokens"] = max(max_tokens, 64)  # headroom if a stray think block appears
    body = json.dumps(payload).encode()
    req = urllib.request.Request(BASE + "/chat/completions", data=body,
                                 headers={"Content-Type": "application/json",
                                          "Authorization": "Bearer sk-local"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                c = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return _strip_think(c) if NO_THINK else c
        except Exception:
            continue
    return ""


READER_SYS = "You answer a question using only the retrieved context. Answer concisely with just the answer; if the context lacks it, say you don't know."
JUDGE_SYS = "You grade an answer against a gold reference. Reply with exactly one word: CORRECT or WRONG."


def judge_correct(raw):
    t = (raw or "").strip().lower()
    if re.search(r"\b(incorrect|not\s+correct|wrong)\b", t):
        return 0
    return 1 if re.search(r"\bcorrect\b", t) else 0


qs = {q["question_id"]: q for q in (json.loads(l) for l in open(f"{AG}/data/lme_s_v/questions.jsonl"))}


def load(plan):
    path = f"{AG}/_external/gkdev/runs/{plan}-lme_s_v-seed0-warm/bundles.jsonl"
    return {json.loads(l)["question_id"]: json.loads(l) for l in open(path)}


def score_plan(plan):
    B = load(plan)
    qids = [q for q in B if q in qs and qs[q].get("answer")]

    def work(qid):
        q = qs[qid]
        passages = B[qid].get("passages") or []
        ctx = "\n".join(f"- {p}" for p in passages) or "(no context)"
        up = f"Context:\n{ctx}\n\nQuestion: {q['question']}\nAnswer:"
        pred = (chat(READER_SYS, up, 128) or "I don't know").strip()
        jp = f"Question: {q['question']}\nGold: {q.get('answer','')}\nAnswer: {pred}\n\nCORRECT or WRONG?"
        corr = judge_correct(chat(JUDGE_SYS, jp, 5))
        return qid, q["question_type"], corr

    acc, by_type = [], defaultdict(list)
    with ThreadPoolExecutor(max_workers=CONC) as ex:
        for f in as_completed([ex.submit(work, q) for q in qids]):
            qid, qt, c = f.result()
            acc.append(c); by_type[qt].append(c)
    return {"n": len(acc),
            "qa_accuracy": round(sum(acc) / len(acc), 4) if acc else None,
            "per_type": {t: round(sum(v) / len(v), 4) for t, v in sorted(by_type.items())}}


results = {}
if os.path.exists(OUT):
    try:
        results = json.load(open(OUT)).get("plans", {})
    except Exception:
        results = {}
for plan in PLANS:
    if plan in results:
        print(f"{plan}: cached {results[plan]['qa_accuracy']}", flush=True); continue
    results[plan] = score_plan(plan)
    print(f"{plan}: qa={results[plan]['qa_accuracy']} n={results[plan]['n']}", flush=True)
    json.dump({"data": "lme_s_v", "reader": MODEL, "note": "Qwen2.5-7B stand-in reader; "
               "rescore bundles with frozen Qwen3-8B for final", "plans": results},
              open(OUT, "w"), indent=2)
print("wrote", OUT)
