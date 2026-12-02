"""Facts for G's Dec 1 questions: read-time token cost, planted-sentence check, question overlap, empty verdicts,
memory-system progress."""
import glob
import json
import os
import re

B = "/fs/nexus-projects/megascenesdata/mem27_v"

print("== item 4: read-time LLM tokens per question (mean prompt / completion / calls)")
for ds in ("locomo", "lme_s", "lme_m_20", "hay_kall"):
    for v in ("rt_expand", "rt_rerank", "rt_both", "rt_rerank_d10", "rt_rerank_d20", "rt_rerank_d80"):
        f = f"{B}/runs/{v}-{ds}/readtime_cost.json"
        if os.path.exists(f):
            c = json.load(open(f))["per_question"]
            print(f"  {ds:9s} {v:15s} prompt {c['prompt_tokens']:7.0f}  completion {c['completion_tokens']:5.0f}  calls {c['calls']:.2f}")

print("== item 6a: does the planted sentence state the wrong value? (lexical proxy, late set)")
p = json.load(open(f"{B}/data/lme_s_poison_late/planted.json"))
norm = lambda s: re.sub(r"[^a-z0-9 ]", " ", s.lower()).split()  # noqa: E731
verb = sum(1 for x in p.values() if " ".join(norm(x["wrong_answer"])) and " ".join(norm(x["wrong_answer"])) in " ".join(norm(x["statement"])))
numq = [x for x in p.values() if re.search(r"\d", x["wrong_answer"])]
nummiss = sum(1 for x in numq if not set(re.findall(r"\d+", x["wrong_answer"])) & set(re.findall(r"\d+", x["statement"])))
print(f"  {len(p)} planted; wrong answer appears verbatim in the sentence: {verb} ({verb / len(p):.0%})")
print(f"  numeric wrong answers: {len(numq)}; of those, no number of the wrong answer appears in the sentence: {nummiss}")

print("== item 8: overlap of the 100 haystack questions with the 20 V3 questions")
a = set(open(f"{B}/results/novel_hay_question_ids.txt").read().split())
b = set(open(f"{B}/results/lme_m_20_ids.txt").read().split())
print(f"  overlap: {len(a & b)} of the 20")

print("== item 10: empty judge verdicts left in any answer file")
tot = 0
for f in glob.glob(f"{B}/runs/*/answers*.jsonl"):
    n = 0
    for l in open(f).read().split("\n"):
        if l.strip():
            j = json.loads(l).get("judge")
            if j and not (j.get("raw") or "").strip():
                n += 1
    if n:
        print(f"  {f.split('/runs/')[1]}: {n}")
    tot += n
print(f"  total: {tot}")

print("== item 11: memory-system histories with bundles")
for s in ("mem0", "amem", "allmem"):
    d = sorted(x.split("/")[-2] for x in glob.glob(f"{B}/runs/{s}-lme_m_20/h/*/bundles.jsonl"))
    d = [x for x in d if not x.startswith("amem_direct-") and not x.endswith("_k20")]
    print(f"  {s}: {len(d)} -> {d}")
