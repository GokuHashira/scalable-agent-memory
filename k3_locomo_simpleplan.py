"""K3 LoCoMo leg (simple-plans, scoped): BM25 retrieval + served Qwen3-8B reader QA on
real LoCoMo (downloaded from snap-research/locomo). No memory writer, so no multi-GPU-hour
ingest. Reports QA accuracy + per-category + evidence-recall@20. Stratified cap per
conversation to finish inside the GPU window. Run via srun on the compute node (reaches
localhost:8000)."""
import json, os, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from rank_bm25 import BM25Okapi

AG = "/fs/gamma-projects/audio/kajayaku/agents"
BASE = os.environ.get("LC_BASE", "http://localhost:8000/v1")
MODEL = os.environ.get("LC_MODEL", "Qwen/Qwen3-8B")
K = 20
CAP = int(os.environ.get("LC_CAP", "12"))   # qa per conversation (stratified by category)
CONC = int(os.environ.get("LC_CONC", "24"))
OUT = f"{AG}/runs/analysis/k3_locomo_simpleplan.json"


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
    if re.search(r"\b(incorrect|not\s+correct|wrong)\b", t):
        return 0
    return 1 if re.search(r"\bcorrect\b", t) else 0


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


data = json.load(open(f"{AG}/_external/locomo_raw/locomo10.json"))
items = []           # (conv_idx, dia_ids[], texts[], qa)
for ci, s in enumerate(data):
    conv = s["conversation"]
    dia_ids, texts = [], []
    for k in conv:
        if re.fullmatch(r"session_\d+", k) and isinstance(conv[k], list):
            for t in conv[k]:
                dia_ids.append(t["dia_id"])
                texts.append(f"{t['speaker']}: {t['text']}")
    # stratified cap by category
    bycat = defaultdict(list)
    for qa in s["qa"]:
        if qa.get("answer") is not None and "question" in qa:
            bycat[qa.get("category")].append(qa)
    picked, i = [], 0
    while len(picked) < CAP and any(bycat.values()):
        for c in sorted(bycat):
            if bycat[c]:
                picked.append(bycat[c].pop(0))
                if len(picked) >= CAP:
                    break
    items.append((ci, dia_ids, texts, picked))

tasks = []
bm25_cache = {}
for ci, dia_ids, texts, picked in items:
    bm = BM25Okapi([tok(t) for t in texts])
    bm25_cache[ci] = (bm, dia_ids, texts)
    for qa in picked:
        tasks.append((ci, qa))


def work(ci, qa):
    bm, dia_ids, texts = bm25_cache[ci]
    scores = bm.get_scores(tok(qa["question"]))
    top = sorted(range(len(texts)), key=lambda i: -scores[i])[:K]
    top_ids = {dia_ids[i] for i in top}
    ctx = "\n".join(f"- {texts[i]}" for i in top)
    ev = set(qa.get("evidence", []) or [])
    hit = int(bool(ev & top_ids)) if ev else None
    up = f"Context (retrieved conversation turns):\n{ctx}\n\nQuestion: {qa['question']}\nAnswer concisely:"
    pred = (chat("Answer using only the context; if absent, say you don't know.", up, 128) or "").strip()
    jp = f"Question: {qa['question']}\nGold: {qa['answer']}\nAnswer: {pred}\n\nCORRECT or WRONG?"
    corr = judge_correct(chat("Reply exactly CORRECT or WRONG.", jp, 5))
    return qa.get("category"), corr, hit


acc, by_cat, hits = [], defaultdict(list), []
with ThreadPoolExecutor(max_workers=CONC) as ex:
    futs = [ex.submit(work, ci, qa) for ci, qa in tasks]
    for f in as_completed(futs):
        cat, corr, hit = f.result()
        acc.append(corr); by_cat[cat].append(corr)
        if hit is not None:
            hits.append(hit)

CAT = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop", 5: "adversarial"}
out = {"dataset": "LoCoMo (snap-research/locomo, 10 convs)", "retriever": "BM25@20",
       "reader": MODEL, "n": len(acc),
       "qa_accuracy": round(sum(acc) / len(acc), 4) if acc else None,
       "evidence_recall@20": round(sum(hits) / len(hits), 4) if hits else None,
       "per_category": {CAT.get(c, c): {"n": len(v), "qa": round(sum(v) / len(v), 4)}
                        for c, v in sorted(by_cat.items())}}
json.dump(out, open(OUT, "w"), indent=2)
print(json.dumps(out, indent=2))
print("wrote", OUT)
