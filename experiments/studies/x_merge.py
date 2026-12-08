"""Merge per-pack memory-system builds (Dec 2 follow-ups) and re-pack them to the frozen 2,048 / 20 budget.

A build task wrote runs/<name>/h/<pack>/ (plus siblings from the same memory: amem_direct-<pack> for A-Mem,
<pack>_k20 for All-Mem). Builds use configs/retrieval_big.yaml (8,192 tokens, 50 results). This writes

  runs/<name>[_<setting>]_big/    every pack's bundles at the 4x budget
  runs/<name>[_<setting>]/        the same rankings re-packed with pack_to_budget(2048, 20): the frozen budget

with maintenance.json summed over packs (per-turn cost recomputed) and merge.json listing missing packs.

  python x_merge.py --run runs/x1_mem0_clean --packs data/x1_clean_packs/packs.txt --system mem0
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = ["src", "."]
from mem27.retrieval.base import pack_to_budget  # noqa: E402

SIBLINGS = {"mem0": [("", "{p}")], "allmem": [("", "{p}"), ("_k20", "{p}_k20")],
            "amem": [("", "{p}"), ("_direct", "amem_direct-{p}")]}


def jl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text().split("\n") if l.strip()]


def merge_maint(files: list[Path]) -> dict:
    ms = [json.loads(f.read_text()) for f in files if f.exists()]
    if not ms:
        return {}
    out = {k: v for k, v in ms[0].items() if k not in ("total", "per_turn", "per_history_reports", "histories", "turns")}
    out["histories"] = sum(m.get("histories", 0) for m in ms)
    out["turns"] = sum(m.get("turns", 0) for m in ms)
    tot: dict[str, float] = {}
    for m in ms:
        for k, v in (m.get("total") or {}).items():
            if isinstance(v, (int, float)):
                tot[k] = tot.get(k, 0) + v
    out["total"] = tot
    out["per_turn"] = {f"{k}_per_turn": v / out["turns"] for k, v in tot.items()} if out["turns"] else {}
    out["packs"] = len(ms)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--system", required=True, choices=sorted(SIBLINGS))
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--max-results", type=int, default=20)
    a = ap.parse_args()
    run = Path(a.run)
    packs = [l.strip() for l in Path(a.packs).read_text().split("\n") if l.strip()]
    for suffix, pat in SIBLINGS[a.system]:
        dirs = [run / "h" / pat.format(p=p) for p in packs]
        have = [d for d in dirs if (d / "bundles.jsonl").exists() and (d / "bundles.jsonl").stat().st_size > 0]
        missing = [str(d.name) for d in dirs if d not in have]
        bundles = [b for d in have for b in jl(d / "bundles.jsonl")]
        # maintenance lives with the main build; siblings share the same memory and cost
        maint = merge_maint([run / "h" / p / "maintenance.json" for p in packs])
        big, small = Path(f"{run}{suffix}_big"), Path(f"{run}{suffix}")
        for d in (big, small):
            d.mkdir(parents=True, exist_ok=True)
            (d / "maintenance.json").write_text(json.dumps(maint, indent=2))
            (d / "merge.json").write_text(json.dumps({"packs": len(packs), "merged": len(have), "missing": missing,
                                                     "bundles": len(bundles)}, indent=2))
        with open(big / "bundles.jsonl", "w") as f:
            for b in bundles:
                f.write(json.dumps(b) + "\n")
        with open(small / "bundles.jsonl", "w") as f:
            for b in bundles:
                p = pack_to_budget(b["note_ids"], b["passages"], b["scores"], a.budget, a.max_results)
                nb = dict(b, note_ids=p.note_ids, passages=p.passages, scores=p.scores, total_tokens=p.total_tokens)
                nb["trace"] = dict(b.get("trace") or {}, repacked_from=str(big), stop_reason=p.stop_reason)
                f.write(json.dumps(nb) + "\n")
        print(f"{small}: {len(bundles)} bundles from {len(have)}/{len(packs)} packs; missing {missing}")


if __name__ == "__main__":
    main()
