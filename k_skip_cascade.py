"""K's AgentIR-style BM25-margin skip cascade + session-concentration signal (K1 baseline,
pending G's skip_cascade.py). Reader-free: turn-recall@20 + % dense-encodings skipped, on V's data."""
import json, sys
from mem27.oracle import paired_bootstrap
AG="/fs/gamma-projects/audio/kajayaku/agents"
K=20
qs=[json.loads(l) for l in open(f"{AG}/data/lme_s_v/questions.jsonl")]
gold={q["question_id"]: set(q["gold_note_ids"]) for q in qs}
def load(p): return {json.loads(l)["question_id"]: json.loads(l) for l in open(f"{AG}/_external/gkdev/runs/{p}-lme_s_v-seed0-warm/bundles.jsonl")}
bm25, dense = load("bm25"), load("dense")
qids=[q["question_id"] for q in qs if q["question_id"] in bm25 and q["question_id"] in dense and gold[q["question_id"]]]
def hit(nids): return int(bool(set(nids[:K]) & gold[q]))
def sess(nid): return nid.split(":")[1] if ":" in nid else nid
# per-question signals
def bm25_margin(q):
    s=bm25[q].get("scores") or [0]
    return (s[0]-s[1])/s[0] if len(s)>=2 and s[0] else 1.0
def sess_conc(q):  # fraction of bm25 top-5 notes in the single most common session
    top=[sess(n) for n in bm25[q]["note_ids"][:5]]
    return max(top.count(x) for x in set(top))/len(top) if top else 0.0
import collections
def rate(pred):  # pred: qid->bool(skip dense, use bm25)
    hits=[int(bool(set((bm25[q] if pred[q] else dense[q])["note_ids"][:K]) & gold[q])) for q in qids]
    return sum(hits)/len(qids), sum(pred.values())/len(qids), hits
always_d={q:False for q in qids}; always_b={q:True for q in qids}
rd,_,hd=rate(always_d); rb,_,hb=rate(always_b)
print(f"n={len(qids)}  always-dense turn-recall@20={rd:.3f}  always-bm25={rb:.3f}")
# AgentIR margin rule: skip dense when bm25 margin >= theta ; sweep theta for ~no loss vs dense
for theta in [0.10,0.15,0.20,0.25,0.30]:
    pred={q: bm25_margin(q)>=theta for q in qids}
    r,sk,h=rate(pred); d=[h[i]-hd[i] for i in range(len(qids))]; pt,lo,hi=paired_bootstrap(d,B=10000,seed=0)
    print(f"  AgentIR margin>={theta:.2f}: recall@20={r:.3f} skipped={sk*100:.1f}%  vs dense {pt:+.3f} [{lo:+.3f},{hi:+.3f}]")
# K session-concentration: skip dense when top-5 bm25 concentrate in one session >= c
for c in [0.6,0.8,1.0]:
    pred={q: sess_conc(q)>=c for q in qids}
    r,sk,h=rate(pred); d=[h[i]-hd[i] for i in range(len(qids))]; pt,lo,hi=paired_bootstrap(d,B=10000,seed=0)
    print(f"  K sess-conc>={c:.1f}:     recall@20={r:.3f} skipped={sk*100:.1f}%  vs dense {pt:+.3f} [{lo:+.3f},{hi:+.3f}]")
# oracle skip (skip whenever bm25 would have been >= dense)
pred={q: hb[qids.index(q)]>=hd[qids.index(q)] for q in qids}
r,sk,_=rate(pred); print(f"  oracle skip:          recall@20={r:.3f} skipped={sk*100:.1f}%")
