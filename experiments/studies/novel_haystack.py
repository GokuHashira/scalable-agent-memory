"""N1 (new experiment): a haystack-size sweep on the same questions and the same evidence.

LongMemEval_M histories hold ~500 sessions; the evidence sessions are a handful of them. For a stratified set of
test questions we build nested haystacks: every evidence session plus the first k distractor sessions of one
seeded permutation of that history's other sessions, for k in --sizes (k = -1 keeps the whole M history).
Because the haystacks are nested and the questions and evidence are fixed, any change in recall or accuracy
across k is caused by the extra distractors alone. That gives a clean "memory size vs retrieval quality" curve
from LongMemEval_S scale (~50 sessions) to M scale (~500) for every retrieval plan.

  python novel_haystack.py --src data/lme_m --n 100 --seed 0 --sizes 0 25 50 100 200 -1 --out-root data
  -> data/hay_k0, data/hay_k25, ..., data/hay_kall  (each with notes.jsonl, questions.jsonl, haystack.json)
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path[:0] = ["scripts", "src", "."]
from make_subset import stratified_ids  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--sizes", type=int, nargs="+", default=[0, 25, 50, 100, 200, -1])
    ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    src = Path(a.src)
    qs = [json.loads(l) for l in (src / "questions.jsonl").read_text().split("\n") if l.strip()]
    pool = [q for q in qs if q.get("split") == a.split]
    keep = set(stratified_ids(pool, a.n, a.seed))
    chosen = [q for q in qs if q["question_id"] in keep]
    hist = {q["history_id"]: q for q in chosen}

    # one pass over the (multi-GB) notes file: group the chosen histories' notes by session
    sessions: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    order: dict[str, list[str]] = defaultdict(list)
    with (src / "notes.jsonl").open() as f:
        for line in f:
            n = json.loads(line)
            if n["history_id"] not in hist:
                continue
            sid = n["session_id"]
            if sid not in sessions[n["history_id"]]:
                order[n["history_id"]].append(sid)
            sessions[n["history_id"]][sid].append(line)

    rng_base = random.Random(a.seed)
    perms = {}
    for h in sorted(hist):
        gold = set(hist[h]["gold_session_ids"])
        others = [s for s in order[h] if s not in gold]
        r = random.Random(f"{a.seed}|{h}")
        r.shuffle(others)
        perms[h] = (gold, others)
    del rng_base

    for k in a.sizes:
        name = "hay_kall" if k < 0 else f"hay_k{k}"
        out = Path(a.out_root) / name
        out.mkdir(parents=True, exist_ok=True)
        stats = {"k": k, "questions": len(chosen), "turns": 0, "sessions": 0, "per_type": defaultdict(int)}
        with (out / "notes.jsonl").open("w") as nf:
            for h in sorted(hist):
                gold, others = perms[h]
                kept = set(gold) | set(others if k < 0 else others[:k])
                for sid in order[h]:  # original (chronological) session order
                    if sid in kept:
                        rows = sessions[h][sid]
                        nf.writelines(rows)
                        stats["turns"] += sum(1 for r in rows if '"turn_idx": -1' not in r)
                        stats["sessions"] += 1
        (out / "questions.jsonl").write_text("".join(json.dumps(q) + "\n" for q in chosen))
        for q in chosen:
            stats["per_type"][q["question_type"]] += 1
        stats["per_type"] = dict(stats["per_type"])
        stats["mean_sessions_per_history"] = stats["sessions"] / len(chosen)
        (out / "haystack.json").write_text(json.dumps(stats, indent=2))
        print(name, json.dumps({k2: v for k2, v in stats.items() if k2 != "per_type"}), flush=True)
    (Path(a.out_root) / "hay_question_ids.txt").write_text("\n".join(sorted(keep)) + "\n")


if __name__ == "__main__":
    main()
