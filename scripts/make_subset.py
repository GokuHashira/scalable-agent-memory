"""Draw a question subset of a dataset, stratified by question type, into a new dataset directory.

Used for the memory systems on LongMemEval, where every question has its own history and ingesting all of them
through an LLM writer is not affordable. The draw is proportional to the type counts (largest remainder),
seeded, and the chosen ids are written next to the data so the subset can be reproduced and shared.

  python scripts/make_subset.py --dataset data/lme_s --split test --n 100 --seed 0 --out data/lme_s_100
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def stratified_ids(questions: list[dict], n: int, seed: int) -> list[str]:
    by_type: dict[str, list[str]] = defaultdict(list)
    for q in questions:
        by_type[q["question_type"]].append(q["question_id"])
    if n > len(questions):
        raise ValueError(f"asked for {n} questions, the split has {len(questions)}")
    exact = {t: n * len(ids) / len(questions) for t, ids in by_type.items()}
    take = {t: int(x) for t, x in exact.items()}
    for t in sorted(exact, key=lambda t: (-(exact[t] - take[t]), t))[: n - sum(take.values())]:
        take[t] += 1
    rng = random.Random(seed)
    chosen: list[str] = []
    for t in sorted(by_type):
        chosen += rng.sample(sorted(by_type[t]), take[t])
    return sorted(chosen)


def main(argv: list[str] | None = None) -> list[str]:
    parser = argparse.ArgumentParser(description="Stratified question subset of a dataset.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    source, out = Path(args.dataset), Path(args.out)
    questions = [json.loads(line) for line in (source / "questions.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    pool = [q for q in questions if q.get("split") == args.split]
    ids = set(stratified_ids(pool, args.n, args.seed))
    kept = [q for q in questions if q["question_id"] in ids]
    histories = {q["history_id"] for q in kept}
    out.mkdir(parents=True, exist_ok=True)
    (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in kept))
    turns = 0
    with (source / "notes.jsonl").open() as src, (out / "notes.jsonl").open("w") as dst:
        for line in src:
            if json.loads(line)["history_id"] in histories:
                dst.write(line)
                turns += 1
    (out / "subset_ids.txt").write_text("\n".join(sorted(ids)) + "\n")
    counts: dict[str, int] = defaultdict(int)
    for q in kept:
        counts[q["question_type"]] += 1
    info = {
        "source": str(source),
        "split": args.split,
        "n": len(kept),
        "seed": args.seed,
        "histories": len(histories),
        "turns": turns,
        "per_type": dict(sorted(counts.items())),
    }
    (out / "subset.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    return sorted(ids)


if __name__ == "__main__":
    main()
