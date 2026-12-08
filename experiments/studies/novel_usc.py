"""N7: universal self-consistency across retrieval plans (Chen et al., 2023, applied to agent memory).

The reader changes ~17% of its answers when unrelated context changes, so any single plan's answer is noisy. For
every question we already have answers from several plans that retrieved different evidence. One extra LLM call
(Qwen3-8B, the reader) reads those answers and returns the one most of them agree on. No new retrieval, no new
reading of evidence.

  python novel_usc.py --runs runs --ds locomo --plans dense-locomo-seed0-warm ... --endpoint URL --out runs/usc-locomo
  -> <out>/answers.jsonl (+ bundles.jsonl copied from the first plan, for the metrics), usc_inputs.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

sys.path[:0] = ["src", "."]
from mem27.eval.llm import ChatLLM  # noqa: E402

PROMPT = """A question about a person's past conversations was answered {n} times, each time from a different set of retrieved excerpts. Some answers may be wrong because the right excerpt was missing or a misleading one was included.

Question: {question}

Answers:
{answers}

Pick the answer that most of the answers agree on (answers with the same meaning agree, even if worded differently). If most answers say the information is not available, say that. Reply with only the chosen answer, nothing else."""


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()] if p.exists() else []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--plans", nargs="+", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = {q["question_id"]: q for q in jl(Path(a.data) / "questions.jsonl")}
    ans = {p: {r["question_id"]: (r.get("answer") or "").strip() for r in jl(runs / p / "answers.jsonl")} for p in a.plans}
    ids = [q for q in qs if all(q in ans[p] for p in a.plans)]
    msgs = []
    for q in ids:
        lines = "\n".join(f"{i}. {squash(ans[p][q])[:300]}" for i, p in enumerate(a.plans, 1))
        msgs.append([{"role": "user", "content": PROMPT.format(n=len(a.plans), question=qs[q]["question"], answers=lines)}])
    llm = ChatLLM(a.endpoint, cache=runs / "_cache" / f"usc.{out.name}.sqlite", max_workers=48,
                  extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    res = llm.map(msgs, max_tokens=120)
    rows = []
    for q, r in zip(ids, res):
        text = (r.get("text") or "").strip()
        rows.append({"question_id": q, "plan": out.name.split("-")[0], "answer": text, "response": text,
                     "reader": {"model": llm.model, "prompt": "usc", "prompt_tokens": r.get("prompt_tokens"),
                                "completion_tokens": r.get("completion_tokens"), "error": r.get("error")},
                     "judge": None})
    (out / "answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    shutil.copy(runs / a.plans[0] / "bundles.jsonl", out / "bundles.jsonl")
    (out / "usc_inputs.json").write_text(json.dumps({"plans": a.plans, "questions": len(ids)}, indent=1))
    print(f"wrote {len(rows)} answers to {out}", flush=True)


if __name__ == "__main__":
    main()
