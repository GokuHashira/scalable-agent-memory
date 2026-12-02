"""Per-run provenance, as the Nov 29 request asks for every rerun: the run directory, the exact command, the commit,
the models, the hardware, and questions attempted / completed / failed (failures stay in the denominator).

  python manifest.py --B /fs/nexus-projects/megascenesdata/mem27_v   -> results/RUN_MANIFEST.md, run_manifest.json
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path


def jl(p: Path) -> list[dict]:
    """JSONL reader that skips a partially written last line (files may be mid-write)."""
    out = []
    if p.exists():
        for l in p.read_text().split("\n"):
            try:
                out.append(json.loads(l)) if l.strip() else None
            except json.JSONDecodeError:
                pass
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", required=True)
    a = ap.parse_args()
    B = Path(a.B)
    runs, data, Q, logs = B / "runs", B / "data", B / "queue", B / "logs" / "tasks"
    commit = subprocess.run(["git", "-C", str(B / "repo"), "rev-parse", "--short", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    branch = subprocess.run(["git", "-C", str(B / "repo"), "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    tasks = {t: t.read_text() for t in list((Q / "done").glob("*.task")) + list((Q / "running").glob("*.task*"))}
    rows = []
    for rd in sorted(p for p in runs.iterdir() if p.is_dir() and (p / "bundles.jsonl").exists()):
        name = rd.name
        m = re.match(r"^[a-z_0-9]+-(.+?)(-seed0-warm)?$", name)
        ds = m.group(1) if m else ""
        if name.startswith("vref_"):
            ds = "lme_s"
        qfile = data / ds / "questions.jsonl"
        attempted = len(jl(qfile)) if qfile.exists() else None
        bundles = jl(rd / "bundles.jsonl")
        ans = jl(rd / "answers.jsonl")
        reader_err = sum(1 for x in ans if x.get("error") or not (x.get("response") or x.get("answer") or "").strip())
        judge_empty = sum(1 for x in ans if x.get("judge") and not (x["judge"].get("raw") or "").strip())
        judged = sum(1 for x in ans if x.get("judge"))
        src = [t for t, body in tasks.items() if f"runs/{name}" in body or f"/{name} " in body or f"{name}\n" in body]
        cmd, host = "", ""
        if src:
            body = tasks[src[0]].splitlines()
            cmd = " ; ".join(l for l in body if l and not l.startswith("#") and not l.startswith("source ")
                             and not l.startswith("stamp ") and not l.startswith("touch "))
            log = logs / (src[0].name.split(".task")[0] + ".log")
            if log.exists():
                hs = re.findall(r"\[(\S+) job=(\d+)\] task \S+ start on (.+)", log.read_text())
                if hs:
                    host = f"{hs[-1][0]} ({hs[-1][2].strip()}, Slurm job {hs[-1][1]})"
        mt = json.loads((rd / "maintenance.json").read_text()) if (rd / "maintenance.json").exists() else {}
        rows.append({"run": name, "dataset": ds, "questions_attempted": attempted, "bundles": len(bundles),
                     "answered": len(ans), "reader_failures": reader_err, "judged": judged,
                     "judge_empty": judge_empty, "task": src[0].name.split(".task")[0] if src else None,
                     "command": cmd, "hardware": host, "writer": mt.get("writer_model"),
                     "histories_built": mt.get("histories")})
    hdr = [f"# Run manifest ({branch} @ {commit})", "",
           "Models for every row: embedder Qwen/Qwen3-Embedding-0.6B; reader Qwen/Qwen3-8B (non-thinking, greedy); "
           "judge openai/gpt-oss-20b (reasoning low); memory-system writer Qwen/Qwen3-8B (temperature 0). "
           "vLLM 0.11.0, torch 2.8.0+cu128. `questions` = in the dataset; `bundles` = retrieved; `answered` = read; "
           "failures are counted, never dropped.", "",
           "| run | dataset | questions | bundles | answered | reader failures | judged | empty verdicts | hardware | task |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hdr.append(f"| {r['run']} | {r['dataset']} | {r['questions_attempted']} | {r['bundles']} | {r['answered']} | "
                   f"{r['reader_failures']} | {r['judged']} | {r['judge_empty']} | {r['hardware']} | {r['task'] or ''} |")
    hdr += ["", "## Commands", ""]
    for r in rows:
        if r["command"]:
            hdr.append(f"- `{r['run']}`: `{r['command'][:400]}`")
    (B / "results" / "RUN_MANIFEST.md").write_text("\n".join(hdr) + "\n")
    (B / "results" / "run_manifest.json").write_text(json.dumps({"commit": commit, "branch": branch, "runs": rows},
                                                                indent=1))
    print(f"{len(rows)} runs; commit {commit}")


if __name__ == "__main__":
    main()
