"""Smoke-test and time OpenAI-compatible LLM endpoints through the project's own client (mem27.eval.llm.ChatLLM).

For each endpoint it sends short arithmetic prompts (checked for correctness) and a batch of long prompts built
from real dataset notes (to measure throughput at reader-sized inputs), concurrently, and writes a JSON report.
Qwen3 models are called with thinking disabled and gpt-oss models with reasoning effort low, the settings the
reader and judge use.

  python scripts/llm_smoke.py --endpoint reader=http://127.0.0.1:8000/v1 --endpoint judge=http://127.0.0.1:8001/v1 \
      --notes data/locomo/notes.jsonl --out logs/llm_smoke.json
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

from mem27.eval.judge import extra_body_for
from mem27.eval.llm import ChatLLM
from mem27.schema import count_tokens, read_jsonl


def long_prompts(notes_path: Path, n: int, target_tokens: int) -> list[str]:
    """`n` different prompts of about `target_tokens` tokens of real note text followed by a short question."""
    texts = [row["text"] for row in read_jsonl(notes_path) if row["turn_idx"] >= 0]
    prompts, at = [], 0
    for i in range(n):
        chunk, used = [], 0
        while used < target_tokens:
            text = texts[at % len(texts)]
            at += 1
            chunk.append(text)
            used += count_tokens(text) + 1
        prompts.append(
            "Here are excerpts from a conversation:\n\n" + "\n".join(chunk) + f"\n\nIn one sentence, what is excerpt "
            f"{1 + i % 5} about?"
        )
    return prompts


def timed(llm: ChatLLM, prompts: list[str], max_tokens: int) -> tuple[list[dict], dict]:
    began = time.perf_counter()
    outs = llm.map([[{"role": "user", "content": p}] for p in prompts], max_tokens=max_tokens)
    seconds = time.perf_counter() - began
    prompt_tokens = sum(o["prompt_tokens"] or 0 for o in outs)
    completion_tokens = sum(o["completion_tokens"] or 0 for o in outs)
    return outs, {
        "requests": len(outs),
        "seconds": seconds,
        "requests_per_s": len(outs) / seconds,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_tokens_per_s": prompt_tokens / seconds,
        "completion_tokens_per_s": completion_tokens / seconds,
    }


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser(description="Smoke-test and time LLM endpoints.")
    parser.add_argument("--endpoint", action="append", required=True, help="NAME=URL; repeat for several servers")
    parser.add_argument("--notes", default=None, help="notes.jsonl to build long prompts from (skipped if absent)")
    parser.add_argument("--n-short", type=int, default=32)
    parser.add_argument("--n-long", type=int, default=64)
    parser.add_argument("--long-tokens", type=int, default=2000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--out", default="logs/llm_smoke.json")
    args = parser.parse_args(argv)
    report: dict = {}
    failed = []
    for spec in args.endpoint:
        name, url = spec.split("=", 1)
        probe = ChatLLM(url)
        llm = ChatLLM(url, model=probe.model, max_workers=args.workers, extra_body=extra_body_for(probe.model))
        short = [f"What is {i} + {i}? Answer with the number only." for i in range(1, args.n_short + 1)]
        outs, timing = timed(llm, short, max_tokens=256)
        correct = sum(
            str(2 * i) in re.findall(r"\d+", o["text"]) for i, o in zip(range(1, args.n_short + 1), outs, strict=True)
        )
        entry = {"model": probe.model, "extra_body": llm.extra_body, "short": {**timing, "correct": correct}}
        entry["short"]["sample"] = outs[0]["text"][:200]
        entry["short"]["empty_answers"] = sum(not o["text"].strip() for o in outs)
        if args.notes and Path(args.notes).exists():
            outs, timing = timed(llm, long_prompts(Path(args.notes), args.n_long, args.long_tokens), max_tokens=128)
            entry["long"] = {**timing, "sample": outs[0]["text"][:300]}
            entry["long"]["empty_answers"] = sum(not o["text"].strip() for o in outs)
        report[name] = entry
        print(json.dumps({name: entry}, indent=2), flush=True)
        if correct < 0.9 * args.n_short:
            failed.append(f"{name}: only {correct}/{args.n_short} short answers correct")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    if failed:
        raise SystemExit("LLM smoke test failed: " + "; ".join(failed))
    print("LLM smoke test passed")
    return report


if __name__ == "__main__":
    main()
