"""N6: let the reader choose its own context. Shrink the evidence bundle to the m excerpts that the memory-retrieval
heads (N4, selected on LongMemEval_S dev) attend to most, to remove the distractors that N1b showed cause most of
the accuracy loss. Control: the same m excerpts in plain hybrid order, so "fewer excerpts" and "better choice of
excerpts" can be told apart.

  python novel_shrink.py --runs runs --data data --ds lme_s --m 3 5 10 --report results/novel/attnheads/report.json
  -> runs/shrinkhead{m}-<ds>/bundles.jsonl, runs/shrinkhyb{m}-<ds>/bundles.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path[:0] = ["src", ".", "scripts"]
from mem27.eval.common import NoteIndex  # noqa: E402
from mem27.eval.packing import pack  # noqa: E402
from mem27.records import write_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ds", required=True)
    ap.add_argument("--m", type=int, nargs="+", default=[3, 5, 10])
    ap.add_argument("--report", required=True, help="novel_attnheads_analyze report.json (selected heads)")
    a = ap.parse_args()
    runs, data = Path(a.runs), Path(a.data)
    rep = json.loads(Path(a.report).read_text())
    heads = [(l, h) for l, h, _ in rep["top_heads"][: rep["chosen_H"]]]
    z = np.load(runs / f"attn_{a.ds}" / "scores.npz")
    s = z["scores"].astype(np.float32)
    s = s / np.clip(s.sum(-1, keepdims=True), 1e-9, None)
    score = sum(s[:, l, h] for l, h in heads)  # [Q, K]
    idx = NoteIndex(data / a.ds / "notes.jsonl", keep_text=True)
    for m in a.m:
        for kind in ("shrinkhead", "shrinkhyb"):
            rows = []
            for i, q in enumerate(z["qid"]):
                c = [x for x in z["cands"][i] if x]
                if kind == "shrinkhead":
                    order = [c[j] for j in np.argsort(-score[i][: len(c)], kind="stable")]
                else:
                    order = c
                b = pack(order[:m], idx.text, None, max_results=m)
                b.update({"question_id": str(q), "plan": f"{kind}{m}", "latency_ms": {"total": 0.0, "stages": {}},
                          "stale_flags": [False] * len(b["note_ids"]), "trace": {"m": m, "heads": heads}})
                rows.append(b)
            write_jsonl(runs / f"{kind}{m}-{a.ds}" / "bundles.jsonl", rows)
            print(kind, m, a.ds, "mean tokens", round(float(np.mean([r["total_tokens"] for r in rows]))), flush=True)


if __name__ == "__main__":
    main()
