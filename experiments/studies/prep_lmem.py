"""X4: all 500 LongMemEval_M questions, split into 10 shards of 50 so the pipeline runs in parallel.

Each question has its own ~500-session history, so a shard is just 50 questions with their notes. Shards keep the
dev/test split field; analyses pool the shards afterwards (x_lmem_report.py).

  python prep_lmem.py --src $B/data/lme_m --out-root $B/data --shards 10
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--shards", type=int, default=10)
    a = ap.parse_args()
    src, root = Path(a.src), Path(a.out_root)
    qs = [json.loads(l) for l in (src / "questions.jsonl").read_text().split("\n") if l.strip()]
    qs.sort(key=lambda q: q["question_id"])
    shard = {q["history_id"]: i % a.shards for i, q in enumerate(qs)}
    outs = []
    for k in range(a.shards):
        d = root / f"lmem_s{k}"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "questions.jsonl", "w") as f:
            for q in qs:
                if shard[q["history_id"]] == k:
                    f.write(json.dumps(q) + "\n")
        outs.append(open(d / "notes.jsonl", "w"))
    n = 0
    with open(src / "notes.jsonl") as f:
        for line in f:
            if not line.strip():
                continue
            # the history id is the note id's prefix; avoid parsing 5.6 GB of JSON
            i = line.index('"note_id": "') + 12
            h = line[i:line.index(":", i)]
            k = shard.get(h)
            if k is None:
                h = json.loads(line).get("history_id")
                k = shard[h]
            outs[k].write(line if line.endswith("\n") else line + "\n")
            n += 1
    for o in outs:
        o.close()
    print(f"{n} notes into {a.shards} shards")


if __name__ == "__main__":
    main()
