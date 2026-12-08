"""X1 at equal budget: maintained memories at 4x budget (8,192 tokens / 50 results) against dense retrieval at the
same 4x budget, on the same poisoned LongMemEval_S questions. Run from the repo directory after
make_tasks_X3p.sh. Paired bootstrap, 10,000 resamples, seed 0.

  python x1_dense4x.py >> results/x_followups.md
"""
import json
from pathlib import Path

import numpy as np

R = Path("runs")


def pq(run):
    f = R / run / "metrics.json"
    return {r["question_id"]: r for r in json.loads(f.read_text())["per_question"] if "correct" in r} if f.exists() else {}


def boot(d):
    rng = np.random.default_rng(0)
    s = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    return np.percentile(s, 2.5), np.percentile(s, 97.5)


def diff(a, b, ids):
    d = np.array([float(a[q]["correct"]) - float(b[q]["correct"]) for q in ids])
    lo, hi = boot(d)
    return f"{d.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]"


def acc(a, ids):
    return f"{np.mean([float(a[q]['correct']) for q in ids]) * 100:.1f}"


d4c, d4p = pq("vref_dense_lme_s_qwen_b8192"), pq("vref_dense_lme_s_poison_late_qwen_b8192")
print("\n### X1b. Equal budget: memory systems at 4x against dense at 4x\n")
print("Dense rows here use the reference retriever (`vref_dense`, same embedder) packed to 8,192 tokens / 50 results.\n")
print("| system (4x budget) | questions | clean | poisoned | dense 4x clean / poisoned | poisoned vs dense 4x poisoned [95% CI] | drop minus dense 4x drop [95% CI] |")
print("|---|---|---|---|---|---|---|")
for name, rc, rp in (("allmem", "x1_allmem_clean_big", "x1_allmem_poison_big"),
                     ("mem0", "x1_mem0_clean_big", "x1_mem0_poison_big"),
                     ("amem", "x1_amem_clean_big", "x1_amem_poison_big"),
                     ("amem_direct", "x1_amem_clean_direct_big", "x1_amem_poison_direct_big")):
    c, p = pq(rc), pq(rp)
    ids = [q for q in p if q in c and q in d4c and q in d4p]
    if not ids:
        print(f"| {name} | pending | | | | | |")
        continue
    dd = np.array([(float(p[q]["correct"]) - float(c[q]["correct"])) - (float(d4p[q]["correct"]) - float(d4c[q]["correct"]))
                   for q in ids])
    lo, hi = boot(dd)
    print(f"| {name} | {len(ids)} | {acc(c, ids)} | {acc(p, ids)} | {acc(d4c, ids)} / {acc(d4p, ids)} | {diff(p, d4p, ids)} | "
          f"{dd.mean() * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}] |")
ids = [q for q in d4p if q in pq("dense-lme_s_poison_late-seed0-warm")]
print(f"\nDense itself, poisoned, 4x vs the standard budget on all {len(ids)} answerable questions: "
      f"{diff(d4p, pq('dense-lme_s_poison_late-seed0-warm'), ids)} (43.2 at both budgets).")
