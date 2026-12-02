"""K6 (retrieval-level): per-plan turn-recall ablation on V's lme_s_v, reader-free.
Each of G's retrieval plans standalone at k=5 and k=20, plus the union ceiling (what a
perfect planner that picks the right plan per question could reach). Complements the
reader-QA cascade ablation (which needs the frozen Qwen3-8B reader)."""
import json
from mem27.oracle import paired_bootstrap

AG = "/fs/gamma-projects/audio/kajayaku/agents"
PLANS = ["bm25", "dense", "hybrid", "bounded", "one_hop", "summary_first"]

qs = [json.loads(l) for l in open(f"{AG}/data/lme_s_v/questions.jsonl")]
gold = {q["question_id"]: set(q["gold_note_ids"]) for q in qs}


def load(p):
    path = f"{AG}/_external/gkdev/runs/{p}-lme_s_v-seed0-warm/bundles.jsonl"
    return {json.loads(l)["question_id"]: json.loads(l) for l in open(path)}


B = {p: load(p) for p in PLANS}
# questions present in every plan and with gold
qids = [q["question_id"] for q in qs
        if gold[q["question_id"]] and all(q["question_id"] in B[p] for p in PLANS)]


def recall(plan, k):
    hits = [int(bool(set(B[plan][q]["note_ids"][:k]) & gold[q])) for q in qids]
    return hits


print(f"n={len(qids)} questions (gold + all {len(PLANS)} plans present)\n")
for k in (5, 20):
    print(f"=== turn-recall@{k} ===")
    base = recall("dense", k)
    bd = sum(base) / len(qids)
    rows = []
    for p in PLANS:
        h = recall(p, k)
        r = sum(h) / len(qids)
        d = [h[i] - base[i] for i in range(len(qids))]
        pt, lo, hi = paired_bootstrap(d, B=10000, seed=0)
        rows.append((p, r, pt, lo, hi))
    for p, r, pt, lo, hi in sorted(rows, key=lambda x: -x[1]):
        tag = "" if p == "dense" else f"  vs dense {pt:+.3f} [{lo:+.3f},{hi:+.3f}]"
        print(f"  {p:14s} recall@{k}={r:.3f}{tag}")
    # union ceiling: a question is 'covered' if ANY plan retrieves gold in top-k
    union = [int(any(set(B[p][q]['note_ids'][:k]) & gold[q] for p in PLANS)) for q in qids]
    print(f"  {'UNION(oracle)':14s} recall@{k}={sum(union)/len(qids):.3f}  "
          f"(ceiling if a perfect planner picked the right plan per question)\n")
