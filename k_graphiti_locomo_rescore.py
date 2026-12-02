"""Authoritative rescoring of the Graphiti-on-LoCoMo bundles with the FROZEN setup:
reader = Qwen3-8B non-thinking + reader_locomo chain-of-note prompt; judge = gpt-oss-20b
with the verbatim LongMemEval 'default' judge prompt (LoCoMo type names do not match the
judge's special sections, so the team harness uses 'default' for all LoCoMo rows).
Budget: 2,048 reader tokens / 20 results, matching every other frozen row.

Reads runs/analysis/graphiti_locomo/bundles.jsonl + data/locomo/questions.jsonl.
Writes runs/analysis/graphiti_locomo_rescored.json (+ answers_rescored.jsonl).

  srun on the node, reader on :8000, judge on :8001:
  .venv/bin/python k_graphiti_locomo_rescore.py \
      --reader-url http://localhost:8000/v1 --reader-model Qwen/Qwen3-8B \
      --judge-url  http://localhost:8001/v1 --judge-model openai/gpt-oss-20b --workers 24
"""
import argparse, json, re, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AG = Path("/fs/gamma-projects/audio/kajayaku/agents")
RUN = AG / "runs" / "analysis" / "graphiti_locomo"
OUT = AG / "runs" / "analysis" / "graphiti_locomo_rescored.json"
ANS = AG / "runs" / "analysis" / "graphiti_locomo_answers_rescored.jsonl"

READER_TMPL = (
    "I will give you excerpts from a long-running conversation between two people, in chronological "
    "order with the date of each session. Please answer the question based on the relevant excerpts. "
    "Answer the question step by step: first extract all the relevant information from the excerpts "
    "(note who said it and the session date of each piece), then reason over it to get the answer. Use "
    "the session dates to work out when things happened (for example, \"yesterday\" in a session dated "
    "8 May 2023 means 7 May 2023). If a fact changed over time, use the most recent value. If the "
    "conversation does not contain the information needed to answer, say that the information is not "
    "available.\n\n\nConversation excerpts:\n\n{history}\n\nCurrent Date: {question_date}\nQuestion: "
    "{question}\n\nReason step by step, then give the answer on the last line as \"Final answer: <answer>\"."
)

JUDGE_DEFAULT = (
    "I will give you a question, a correct answer, and a response from a model. Please answer yes if the "
    "response contains the correct answer. Otherwise, answer no. If the response is equivalent to the "
    "correct answer or contains all the intermediate steps to get the correct answer, you should also "
    "answer yes. If the response only contains a subset of the information required by the answer, answer "
    "no. \n\nQuestion: {question}\n\nCorrect Answer: {answer}\n\nModel Response: {response}\n\nIs the model "
    "response correct? Answer yes or no only."
)

TOK_BUDGET = 2048


def post(url, model, messages, max_tokens, no_think=False):
    body = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": max_tokens}
    if no_think:
        body["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(url + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer sk-local"})
    for _ in range(3):
        try:
            with urllib.request.urlopen(req, timeout=240) as r:
                c = json.loads(r.read())["choices"][0]["message"]["content"] or ""
                return re.sub(r"<think>.*?</think>", "", c, flags=re.S).strip()
        except Exception:
            continue
    return ""


def build_history(evidence):
    """Concatenate evidence (turns first, then facts, then entities) up to ~2048 tokens."""
    order = {"turn": 0, "fact": 1, "entity": 2}
    items = sorted(evidence, key=lambda e: order.get(e.get("kind"), 3))
    lines, used = [], 0
    for e in items:
        t = (e.get("text") or "").strip()
        if not t:
            continue
        cost = max(1, len(t) // 4)
        if used + cost > TOK_BUDGET:
            break
        lines.append("- " + t)
        used += cost
    return "\n".join(lines) or "(no memory retrieved)"


def final_answer(text):
    m = list(re.finditer(r"final answer\s*:\s*(.+)", text or "", re.I))
    return m[-1].group(1).strip() if m else (text or "").strip()


def parse_label(text):
    t = re.sub(r"<think>.*?</think>", "", (text or ""), flags=re.S).strip().lower()
    t = t.split("</think>")[-1].strip()
    return bool(re.match(r"\s*yes\b", t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reader-url", default="http://localhost:8000/v1")
    ap.add_argument("--reader-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--judge-url", default="http://localhost:8001/v1")
    ap.add_argument("--judge-model", default="openai/gpt-oss-20b")
    ap.add_argument("--workers", type=int, default=24)
    a = ap.parse_args()

    qmap = {json.loads(l)["question_id"]: json.loads(l)
            for l in (AG / "data" / "locomo" / "questions.jsonl").open()}
    bundles = [json.loads(l) for l in (RUN / "bundles.jsonl").open()]
    bundles = [b for b in bundles if b["question_id"] in qmap]
    print(f"rescoring {len(bundles)} bundles", flush=True)

    def work(b):
        q = qmap[b["question_id"]]
        hist = build_history(b.get("evidence", []))
        prompt = READER_TMPL.format(history=hist, question_date=q.get("question_date", ""), question=q["question"])
        raw = post(a.reader_url, a.reader_model, [{"role": "user", "content": prompt}], 512, no_think=True)
        pred = final_answer(raw)
        jp = JUDGE_DEFAULT.format(question=q["question"], answer=q["answer"], response=pred)
        jraw = post(a.judge_url, a.judge_model, [{"role": "user", "content": jp}], 512)
        return {"question_id": b["question_id"], "question_type": q["question_type"],
                "answer": pred, "correct": parse_label(jraw), "judge_raw": jraw[:200]}

    rows = []
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for f in as_completed([ex.submit(work, b) for b in bundles]):
            rows.append(f.result())

    with ANS.open("w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    by_type = defaultdict(list)
    for r in rows:
        by_type[r["question_type"]].append(r["correct"])
    res = {"dataset": "LoCoMo", "system": "graphiti", "reader": a.reader_model, "judge": a.judge_model,
           "n": len(rows),
           "qa_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else None,
           "per_type": {t: {"n": len(v), "qa": round(sum(v) / len(v), 4)} for t, v in sorted(by_type.items())}}
    OUT.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
