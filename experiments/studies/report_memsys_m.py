"""V8: memory systems on LongMemEval_M-20. Accuracy against dense (paired bootstrap) and writer cost per turn.

  python report_memsys_m.py            (run from $B)
"""
import json
from pathlib import Path

import numpy as np

R = Path("runs")
rng = np.random.default_rng(0)
NAN = float("nan")


def pq(r):
    f = R / r / "metrics.json"
    if not f.exists():
        return {}
    return {x["question_id"]: x for x in json.loads(f.read_text())["per_question"] if "correct" in x}


def mean_or_nan(v):
    return float(np.mean(v)) if v else NAN


REF = "dense-lme_m_20-seed0-warm"
RUNS = [REF, "hybrid-lme_m_20-seed0-warm", "bm25-lme_m_20-seed0-warm", "rt_both-lme_m_20",
        "allmem-lme_m_20", "mem0-lme_m_20", "amem-lme_m_20", "amem_direct-lme_m_20"]
ref = pq(REF)
print("| run | n | accuracy | Δ vs dense [95% CI] | bundle tokens | turn recall@20 | all gold sessions in bundle |")
print("|---|---|---|---|---|---|---|")
for r in RUNS:
    a = pq(r)
    if not a:
        print(f"| {r} | missing | | | | | |")
        continue
    ids = [q for q in a if q in ref]
    d = np.array([float(a[q]["correct"]) - float(ref[q]["correct"]) for q in ids])
    s = d[rng.integers(0, len(d), (10000, len(d)))].mean(1)
    acc = np.mean([float(a[q]["correct"]) for q in a])
    tok = np.mean([a[q].get("total_tokens", 0) for q in a])
    t20 = mean_or_nan([a[q]["turn_recall@20"] for q in a if a[q].get("turn_recall@20") is not None])
    sa = mean_or_nan([a[q]["sess_all_bundle"] for q in a if a[q].get("sess_all_bundle") is not None])
    print(f"| {r} | {len(a)} | {acc * 100:.1f} | {d.mean() * 100:+.1f} [{np.percentile(s, 2.5) * 100:+.1f}, "
          f"{np.percentile(s, 97.5) * 100:+.1f}] | {tok:.0f} | {t20:.3f} | {sa:.2f} |")

print("\nper question type (accuracy %, n):")
for r in (REF, "allmem-lme_m_20", "mem0-lme_m_20", "amem-lme_m_20"):
    a = pq(r)
    if not a:
        continue
    by = {}
    for x in a.values():
        by.setdefault(x.get("question_type", "?"), []).append(float(x["correct"]))
    print(r, {k: (round(np.mean(v) * 100, 1), len(v)) for k, v in sorted(by.items())})

for r in ("mem0-lme_m_20", "amem-lme_m_20", "amem_direct-lme_m_20"):
    f = R / r / "answers.jsonl"
    if f.exists():
        ans = [json.loads(l) for l in f.read_text().split("\n") if l.strip()]
        empty = sum(1 for x in ans if not x.get("judge") or x["judge"].get("correct") is None)
        print(f"{r}: {len(ans)} answers, {empty} without a verdict")

print("\nwriter cost per ingested turn:")
for r in ("allmem-lme_m_20", "mem0-lme_m_20", "amem-lme_m_20"):
    f = R / r / "maintenance.json"
    if not f.exists():
        continue
    m = json.loads(f.read_text())
    p, t = m["per_turn"], m["total"]
    print(f"{r}: histories {m['histories']}, turns {m['turns']}, calls/turn {p['llm_calls_per_turn']:.3f}, "
          f"prompt+completion tokens/turn {p['llm_prompt_tokens_per_turn'] + p['llm_completion_tokens_per_turn']:.0f}, "
          f"embedded/turn {p.get('embedded_texts_per_turn', NAN):.2f}, LLM s/turn {p['llm_seconds_per_turn']:.3f}, "
          f"build GPU-hours total {t.get('build_seconds', NAN) / 3600:.1f}, "
          f"writer tokens per history {(t['llm_prompt_tokens'] + t['llm_completion_tokens']) / m['histories'] / 1e6:.1f}M")

rt = pq("rt_both-lme_m_20")
if rt:
    rtq = np.mean([x.get("readtime_llm_tokens", NAN) for x in rt.values()])
    print("rt_both read-time LLM tokens per question (if logged):", rtq)
