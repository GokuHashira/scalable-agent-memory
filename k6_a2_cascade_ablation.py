"""K6 a2 cost-cascade ablation (reader-free), on lme_s_k (has emb + a2/ref bundles;
same qids as lme_s). The a2 cascade escalates ref:p1 -> ref:p2 -> ref:p5, stopping early
when the cosine margin clears tau. Question: does early-stopping preserve recall while
cutting cost vs always running the best (most expensive) rung? Compares the cascade to
each rung alone on turn-recall@20 and on realized cost (rungs run, retrieval tokens)."""
import json
from mem27.oracle import paired_bootstrap

AG = "/fs/gamma-projects/audio/kajayaku/agents"
K = 20
RUNGS = ["ref:p1", "ref:p2", "ref:p5"]

qs = [json.loads(l) for l in open(f"{AG}/data/lme_s_k/questions.jsonl")]
gold = {q["question_id"]: set(q["gold_note_ids"]) for q in qs}


def load(run):
    return {json.loads(l)["question_id"]: json.loads(l)
            for l in open(f"{AG}/runs/{run}/bundles.jsonl")}


a2 = load("a2_lme_s_k_seed0_warm")
rung = {p: load(f"ref_p{p.split('p')[1]}_lme_s_k_seed0_warm") for p in RUNGS}

qids = [q for q in a2 if q in gold and gold[q] and all(q in rung[p] for p in RUNGS)]
print(f"n={len(qids)}  (gold + a2 + all rungs present)  tau={a2[qids[0]]['trace'].get('tau_margin')}\n")


def hits(bundles):
    return [int(bool(set(bundles[q]["note_ids"][:K]) & gold[q])) for q in qids]


# recall of each rung alone (planner-off at that rung)
base = None
print("=== recall@20 and cost ===")
rows = []
for p in RUNGS:
    h = hits(rung[p]); r = sum(h) / len(qids)
    rows.append((p, r, h))
# a2 cascade
ha = hits(a2); ra = sum(ha) / len(qids)

# cost: mean rungs run and retrieval tokens for a2; rung cost = its total_tokens
def mean_tok(bundles):
    return sum(bundles[q].get("total_tokens", 0) for q in qids) / len(qids)


a2_rungs_run = sum(a2[q]["trace"].get("rungs_run", 1) for q in qids) / len(qids)
a2_tok = sum(a2[q]["trace"].get("cumulative_retrieval_tokens",
                                a2[q].get("total_tokens", 0)) for q in qids) / len(qids)
# fraction of questions that stopped at each rung
from collections import Counter
stop = Counter(a2[q]["trace"].get("chosen_plan") for q in qids)

best_rung = max(rows, key=lambda x: x[1])
for p, r, h in rows:
    print(f"  {p} alone:   recall@20={r:.3f}  mean_tokens={mean_tok(rung[p]):.0f}")
print(f"  a2 cascade:  recall@20={ra:.3f}  mean_rungs_run={a2_rungs_run:.2f}  "
      f"mean_retr_tokens={a2_tok:.0f}")
print(f"  a2 stop distribution: {dict(stop)}")
print()
# a2 vs best single rung (does cascade match best recall?)
hb = best_rung[2]
d = [ha[i] - hb[i] for i in range(len(qids))]
pt, lo, hi = paired_bootstrap(d, B=10000, seed=0)
print(f"a2 vs best rung ({best_rung[0]}, recall {best_rung[1]:.3f}): "
      f"{pt:+.3f} [{lo:+.3f},{hi:+.3f}]  "
      f"(cascade runs {a2_rungs_run:.2f} rungs vs always-{best_rung[0]}=1)")
# a2 vs cheapest rung p1
h1 = rows[0][2]
d1 = [ha[i] - h1[i] for i in range(len(qids))]
pt1, lo1, hi1 = paired_bootstrap(d1, B=10000, seed=0)
print(f"a2 vs cheapest rung (ref:p1, recall {rows[0][1]:.3f}): {pt1:+.3f} [{lo1:+.3f},{hi1:+.3f}]")
