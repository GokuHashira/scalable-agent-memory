"""Second judge on a LoCoMo subsample, agreement with the official judge, and the 20-answer spot-check sheet.

Draws --n answers stratified over the six plan runs (seed 0), judges them again with a second model (Qwen3-32B,
non-thinking, LongMemEval judge prompts) and reports raw agreement, Cohen's kappa, per-type agreement and the
disagreements. Also writes a 20-answer sheet (seed 0) with both judges' labels for the human spot check.

  python second_judge.py --data data/locomo --runs runs/{bm25,...}-locomo-seed0-warm --endpoint URL --out results/second_judge
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = ["src", "."]
from mem27.eval.judge import judge_prompt, load_judge_prompts, parse_label  # noqa: E402
from mem27.eval.llm import ChatLLM  # noqa: E402
from mem27.records import Question, read_jsonl  # noqa: E402


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = {q.question_id: q for q in read_jsonl(Path(a.data) / "questions.jsonl", Question)}
    rows = []
    for r in a.runs:
        for line in (Path(r) / "answers.jsonl").read_text().split("\n"):
            if not line.strip():
                continue
            x = json.loads(line)
            if (x.get("judge") or {}).get("correct") is not None:
                rows.append((Path(r).name, x))
    rng = random.Random(0)
    by_run = defaultdict(list)
    for r, x in rows:
        by_run[r].append(x)
    per = max(1, a.n // len(by_run))
    sample = [(r, x) for r in sorted(by_run) for x in rng.sample(by_run[r], min(per, len(by_run[r])))]
    prompts = load_judge_prompts("configs/prompts/judge.txt")
    llm = ChatLLM(a.endpoint, cache=out / "judge2.sqlite", max_workers=48,
                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    res = llm.map([[{"role": "user", "content": judge_prompt(prompts, qs[x["question_id"]], x.get("answer") or "")}]
                   for _, x in sample], max_tokens=16)
    recs = []
    for (r, x), o in zip(sample, res):
        q = qs[x["question_id"]]
        recs.append({"run": r, "question_id": q.question_id, "question_type": q.question_type, "question": q.question,
                     "gold": q.answer, "answer": x.get("answer"), "official": bool(x["judge"]["correct"]),
                     "second": parse_label(o.get("text", "")), "second_raw": o.get("text", "")})
    A = [r["official"] for r in recs]
    S = [r["second"] for r in recs]
    by_t = defaultdict(list)
    for r in recs:
        by_t[r["question_type"]].append(r["official"] == r["second"])
    report = {"n": len(recs), "second_judge": llm.model, "agreement": sum(x == y for x, y in zip(A, S)) / len(recs),
              "kappa": kappa(A, S), "acc_official": sum(A) / len(A), "acc_second": sum(S) / len(S),
              "per_type_agreement": {t: sum(v) / len(v) for t, v in sorted(by_t.items())},
              "disagreements": sum(x != y for x, y in zip(A, S))}
    (out / "second_judge.json").write_text(json.dumps(report, indent=2))
    (out / "second_judge_rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    # 20-answer spot-check sheet (seed 0), both labels shown, human column left empty
    sheet = random.Random(0).sample(recs, min(20, len(recs)))
    lines = ["# Spot check: 20 LoCoMo answers (seed 0)", "",
             "Fill `human` with Y (correct) or N. Official = gpt-oss-20b, second = Qwen3-32B-AWQ.", "",
             "| # | run | type | question | gold | answer (final line) | official | second | human |",
             "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(sheet, 1):
        ans = (r["answer"] or "").strip().splitlines()[-1:] or [""]
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")[:160]  # noqa: E731
        lines.append(f"| {i} | {r['run'].split('-')[0]} | {r['question_type']} | {cell(r['question'])} | {cell(r['gold'])} | "
                     f"{cell(ans[0])} | {'Y' if r['official'] else 'N'} | {'Y' if r['second'] else 'N'} |  |")
    (out / "spotcheck_sheet.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
