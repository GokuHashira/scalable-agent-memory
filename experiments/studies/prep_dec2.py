"""Dec 2 follow-ups: datasets and config for the memory-system builds (X1, X2) and the budget check (X3).

  X1  LongMemEval_S, the 100-question memory-system subset (docs/final/lme_s_100_ids.txt), clean and with the planted false
      sentence (lme_s_poison_late), in packs of 5 histories -> data/x1_clean_packs/pNN, data/x1_poison_packs/pNN
  X2  LoCoMo, one dataset per conversation -> data/x2_locomo_h/<history_id>
  X3  configs/retrieval_big.yaml: the frozen config with 4x the budget (8,192 tokens, 50 results). Memory systems
      are built once with it; the 2,048 / 20 bundles are re-packed from the same ranking (pack_to_budget is greedy
      in rank order, so the small pack is a prefix of the large one).

  python prep_dec2.py          (run from the repo directory)
"""
import json
import re
from pathlib import Path

D = Path("data")


def jl(p):
    return [json.loads(l) for l in Path(p).read_text().split("\n") if l.strip()]


def hid_of(n):
    return n.get("history_id") or n["note_id"].split(":", 1)[0]


def write_subset(src, hids, out):
    hids = list(hids)
    out.mkdir(parents=True, exist_ok=True)
    keep = set(hids)
    qs = [q for q in jl(src / "questions.jsonl") if q["history_id"] in keep]
    with open(out / "questions.jsonl", "w") as f:
        for q in qs:
            f.write(json.dumps(q) + "\n")
    n = 0
    with open(src / "notes.jsonl") as fi, open(out / "notes.jsonl", "w") as fo:
        for line in fi:
            if not line.strip():
                continue
            if hid_of(json.loads(line)) in keep:
                fo.write(line if line.endswith("\n") else line + "\n")
                n += 1
    (out / "histories.txt").write_text("\n".join(hids) + "\n")
    return len(qs), n


def main():
    ids = [l.strip() for l in Path("docs/final/lme_s_100_ids.txt").read_text().split("\n") if l.strip()]
    lme = {q["question_id"]: q for q in jl(D / "lme_s/questions.jsonl")}
    hids = sorted({lme[i]["history_id"] for i in ids if i in lme})
    pois = {q["history_id"] for q in jl(D / "lme_s_poison_late/questions.jsonl")}
    hp = [h for h in hids if h in pois]
    print(f"X1: {len(hids)} histories in the 100 subset, {len(hp)} of them have a planted sentence")
    for name, src, hs in (("x1_clean_packs", D / "lme_s", hp), ("x1_poison_packs", D / "lme_s_poison_late", hp)):
        packs = [hs[i:i + 5] for i in range(0, len(hs), 5)]
        for k, p in enumerate(packs):
            nq, nn = write_subset(src, p, D / name / f"p{k:02d}")
        (D / name / "packs.txt").write_text("\n".join(f"p{k:02d}" for k in range(len(packs))) + "\n")
        print(name, len(packs), "packs")
    # same question ids for the clean and poisoned scoring sets
    (D / "x1_ids.txt").write_text("\n".join(hp) + "\n")

    loc = jl(D / "locomo/questions.jsonl")
    lh = sorted({q["history_id"] for q in loc})
    for h in lh:
        write_subset(D / "locomo", [h], D / "x2_locomo_h" / h)
    (D / "x2_locomo_h/histories.txt").write_text("\n".join(lh) + "\n")
    print("X2:", len(lh), "LoCoMo conversations")

    cfg = Path("configs/retrieval.yaml").read_text()
    big = re.sub(r"^budget_tokens: \d+", "budget_tokens: 8192", cfg, flags=re.M)
    big = re.sub(r"^max_results: \d+", "max_results: 50", big, flags=re.M)
    assert big != cfg
    Path("configs/retrieval_big.yaml").write_text(big)
    print("wrote configs/retrieval_big.yaml")


if __name__ == "__main__":
    main()
