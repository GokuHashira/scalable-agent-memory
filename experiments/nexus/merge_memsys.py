"""Merge the per-history memory-system runs on the LongMemEval_M subset into one run directory per setting.

Each task wrote runs/<system>-lme_m_20/h/<history>/ (plus a sibling for the second retrieval setting written
from the same memory: <history>_k20 for All-Mem, amem_direct-<history> for A-Mem). This writes
runs/<setting>-lme_m_20/{bundles.jsonl, maintenance.json, merge.json}, with cost totals summed over histories
and per-turn cost recomputed, and lists every history that is missing so it stays in the denominator.

  python merge_memsys.py --runs "$MEM27_BASE/runs" --histories "$MEM27_BASE/data/lme_m_20_h/histories.txt"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

SETTINGS = {  # setting -> (system dir, per-history subdir pattern)
    "mem0": ("mem0", "{h}"),
    "amem": ("amem", "{h}"),
    "amem_direct": ("amem", "amem_direct-{h}"),
    "allmem": ("allmem", "{h}"),
    "allmem_k20": ("allmem", "{h}_k20"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--histories", required=True)
    ap.add_argument("--ds", default="lme_m_20")
    a = ap.parse_args()
    runs, hist = Path(a.runs), Path(a.histories).read_text().split()
    summary = {}
    for setting, (system, pat) in SETTINGS.items():
        rows, infos, missing = [], [], []
        base = runs / f"{system}-{a.ds}" / "h"
        # per-history dirs and pack dirs (several histories in one run); keep one bundle per question
        cands = sorted(base.glob(pat.format(h="*"))) if base.exists() else []
        seen: dict[str, str] = {}
        for d in cands:
            if not (d / "bundles.jsonl").exists():
                continue
            if setting in ("mem0", "amem", "allmem") and ("_k20" in d.name or d.name.startswith("amem_direct-")):
                continue
            for l in (d / "bundles.jsonl").read_text().split("\n"):
                if l.strip():
                    seen.setdefault(json.loads(l)["question_id"], l)
            m = d / "maintenance.json"
            if m.exists():
                infos.append(json.loads(m.read_text()))
        rows = list(seen.values())
        qids = set(seen)
        hq = {h: h for h in hist}  # LongMemEval: history_id == question_id
        missing = [h for h in hist if hq[h] not in qids]
        if not rows:
            summary[setting] = {"histories_done": 0, "missing": missing}
            continue
        out = runs / f"{setting}-{a.ds}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "bundles.jsonl").write_text("\n".join(rows) + "\n")
        total: dict[str, float] = {}
        for info in infos:
            for k, v in info.get("total", {}).items():
                if isinstance(v, (int, float)):
                    total[k] = total.get(k, 0) + v
        turns = sum(info.get("turns", 0) for info in infos)
        merged = {
            "system": infos[0].get("system") if infos else setting,
            "dataset": a.ds,
            "writer_model": infos[0].get("writer_model") if infos else None,
            "encoder": infos[0].get("encoder") if infos else None,
            "histories": len(infos),
            "turns": turns,
            "total": total,
            "per_turn": {f"{k}_per_turn": v / turns for k, v in total.items()} if turns else {},
            "per_history_reports": infos,
        }
        (out / "maintenance.json").write_text(json.dumps(merged, indent=2))
        info = {"histories_done": len(hist) - len(missing), "missing": missing, "questions": len(rows), "turns": turns}
        (out / "merge.json").write_text(json.dumps(info, indent=2))
        summary[setting] = info
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
