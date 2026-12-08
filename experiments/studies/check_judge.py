"""Find answer files whose judge verdicts are mostly empty (gpt-oss-20b under tensor parallel on A4000 pairs
returned empty text, which parse_label scores as wrong).

  python check_judge.py --runs $B/runs            # list bad files: <run_dir> <answers file> <empty fraction>
  python check_judge.py --file runs/x/answers.jsonl --max-empty 0.1   # exit 1 if that file is bad (task guard)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def empty_fraction(path: Path) -> tuple[float, int]:
    rows = [json.loads(l) for l in path.read_text().split("\n") if l.strip()]
    js = [r.get("judge") for r in rows if r.get("judge")]
    if not js:
        return 0.0, 0
    return sum(1 for j in js if not (j.get("raw") or "").strip()) / len(js), len(js)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs")
    ap.add_argument("--file")
    ap.add_argument("--max-empty", type=float, default=0.1)
    a = ap.parse_args()
    if a.file:
        f, n = empty_fraction(Path(a.file))
        print(f"{a.file}: {n} judged, {f:.1%} empty verdicts")
        sys.exit(1 if f > a.max_empty else 0)
    for p in sorted(Path(a.runs).glob("*/answers*.jsonl")):
        f, n = empty_fraction(p)
        if n and f > a.max_empty:
            print(p.parent.name, p.name, f"{f:.3f}", n)


if __name__ == "__main__":
    main()
