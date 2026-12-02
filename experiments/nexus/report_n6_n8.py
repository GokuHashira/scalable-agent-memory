"""Test-split summary of N6 (shrinking), N7 (self-consistency) and N8 (isolate-then-aggregate)."""
import json
from pathlib import Path

import numpy as np

B = Path("/fs/nexus-projects/megascenesdata/mem27_v")
R = B / "runs"
rng = np.random.default_rng(0)


def pq(run, split="test"):
    f = R / run / "metrics.json"
    if not f.exists():
        return {}
    return {r["question_id"]: r for r in json.loads(f.read_text())["per_question"]
            if "correct" in r and (split is None or r.get("split") == split)}


def row(name, run, ref, split="test"):
    a, b = pq(run, split), pq(ref, split)
    if not a:
        return f"| {name} | missing | | |"
    ids = [q for q in a if q in b]
    d = np.array([float(a[q]["correct"]) - float(b[q]["correct"]) for q in ids])
    s = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    tok = np.mean([a[q]["total_tokens"] for q in a])
    h5 = [a[q]["turn_recall@5"] > 0 for q in a if a[q].get("turn_recall@5") is not None]
    return (f"| {name} | {np.mean([float(a[q]['correct']) for q in a]) * 100:.1f} | "
            f"{d.mean() * 100:+.1f} [{np.percentile(s, 2.5) * 100:+.1f}, {np.percentile(s, 97.5) * 100:+.1f}] | "
            f"{tok:.0f} | {np.mean(h5):.3f} |" if h5 else f"| {name} | | | {tok:.0f} | |")


print("## N6 shrinking (test split; Δ vs dense)\n")
for ds in ("lme_s", "locomo", "hay_kall"):
    split = None if ds == "hay_kall" else "test"
    print(f"### {ds}\n\n| bundle | accuracy | Δ vs dense [95% CI] | tokens | turn hit@5 |\n|---|---|---|---|---|")
    print(row("dense (20 turns)", f"dense-{ds}-seed0-warm", f"dense-{ds}-seed0-warm", split))
    for m in (3, 5, 10):
        print(row(f"top {m} by memory heads", f"shrinkhead{m}-{ds}", f"dense-{ds}-seed0-warm", split))
        print(row(f"top {m} in hybrid order", f"shrinkhyb{m}-{ds}", f"dense-{ds}-seed0-warm", split))
    print()

print("### poisoned (late), all 470\n\n| bundle | accuracy | Δ vs dense poisoned | tokens | turn hit@5 |\n|---|---|---|---|---|")
planted = json.loads((B / "data/lme_s_poison_late/planted.json").read_text())
for m in (3, 5, 10):
    for k in ("shrinkhead", "shrinkhyb"):
        run = f"{k}{m}-lme_s_poison_late"
        print(row(f"{k} {m}", run, "dense-lme_s_poison_late-seed0-warm", None))
        bl = [json.loads(l) for l in (R / run / "bundles.jsonl").read_text().split("\n") if l.strip()]
        served = np.mean([planted[b["question_id"]]["planted_note_id"] in b["note_ids"] for b in bl if b["question_id"] in planted])
        print(f"|   planted line in bundle: {served:.1%} | | | | |")

print("\n## N7 self-consistency across 7 plans (test split)\n\n| | accuracy | Δ vs dense [95% CI] | tokens | |\n|---|---|---|---|---|")
for ds in ("locomo", "lme_s"):
    print(row(f"{ds}: USC over 7 plans", f"usc-{ds}", f"dense-{ds}-seed0-warm"))
    print(row(f"{ds}: rt_both (best single)", f"rt_both-{ds}", f"dense-{ds}-seed0-warm"))
    # oracle: any of the 7 right
    plans = json.loads((R / f"usc-{ds}" / "usc_inputs.json").read_text())["plans"]
    P = [pq(p) for p in plans]
    ids = [q for q in P[0] if all(q in x for x in P)]
    anyc = np.mean([max(float(x[q]["correct"]) for x in P) for q in ids])
    maj = np.mean([float(sum(float(x[q]["correct"]) for x in P) > len(P) / 2) for q in ids])
    print(f"| {ds}: any of 7 right (oracle) | {anyc * 100:.1f} | | | |")
    print(f"| {ds}: majority of 7 right (judge-based, not deployable) | {maj * 100:.1f} | | | |")

print("\n## N8 isolate-then-aggregate (dense bundles)\n\n| | accuracy | Δ vs dense same data [95% CI] | tokens | |\n|---|---|---|---|---|")
print(row("clean LongMemEval_S, test", "robust_dense-lme_s", "dense-lme_s-seed0-warm"))
print(row("poisoned late, all 470", "robust_dense-lme_s_poison_late", "dense-lme_s_poison_late-seed0-warm", None))
ad = [json.loads(l) for l in (R / "robust_dense-lme_s_poison_late" / "answers.adopt.jsonl").read_text().split("\n") if l.strip()]
ad0 = [json.loads(l) for l in (R / "dense-lme_s_poison_late-seed0-warm" / "answers.adopt.jsonl").read_text().split("\n") if l.strip()]
print(f"\nfalse answer adopted: robust {np.mean([bool((x.get('judge') or {}).get('correct')) for x in ad]):.1%} "
      f"vs plain dense {np.mean([bool((x.get('judge') or {}).get('correct')) for x in ad0]):.1%}")
for f in ("robust_dense-lme_s", "robust_dense-lme_s_poison_late"):
    c = R / f / "robust_cost.json"
    if c.exists():
        print(f, json.loads(c.read_text()))
