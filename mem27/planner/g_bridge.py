"""K1 bridge: make G's real-plan bundles readable by K's oracle.

G's native pipeline (`_external/gkdev`) writes bundles.jsonl in the shared schema but tags
the plan field with its research ids p0..p5 (p0=bm25, p1=dense, p2=hybrid, p3=summary_first,
p4=one_hop, p5=bounded). K's oracle expects the canonical ladder names ref:p0..ref:p5. This
relabels G's bundles (same ladder, same index) into K-run dirs K's oracle can score — the
`MEM27_FIXED_PLAN_IMPL=g` flip realised against G's *actual* bundles.

  python -m mem27.planner.g_bridge --g-runs-glob '_external/gkdev/runs/{plan}-lme_s_k-seed0-warm' \
      --out-root runs --tag lme_s_k_g_seed0_warm
"""
from __future__ import annotations

import argparse
import json
import os

G_NAME_TO_PK = {"bm25": "p0", "dense": "p1", "hybrid": "p2",
                "summary_first": "p3", "one_hop": "p4", "bounded": "p5"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--g-runs-glob", required=True,
                    help="pattern with {plan}, e.g. '_external/gkdev/runs/{plan}-lme_s_k-seed0-warm'")
    ap.add_argument("--out-root", default="runs")
    ap.add_argument("--tag", default="lme_s_k_g_seed0_warm")
    args = ap.parse_args()

    made = []
    for gname, pk in G_NAME_TO_PK.items():
        src = args.g_runs_glob.format(plan=gname)
        bpath = os.path.join(src, "bundles.jsonl")
        if not os.path.exists(bpath):
            print(f"  SKIP {gname}: {bpath} missing")
            continue
        out_dir = os.path.join(args.out_root, f"ref_{pk}_{args.tag}")
        os.makedirs(out_dir, exist_ok=True)
        n = 0
        with open(os.path.join(out_dir, "bundles.jsonl"), "w") as w:
            for line in open(bpath):
                d = json.loads(line)
                d["plan"] = f"ref:{pk}"          # relabel to K's ladder
                d["trace"] = {**(d.get("trace") or {}), "impl": "g-real", "g_plan": gname}
                w.write(json.dumps(d) + "\n")
                n += 1
        made.append((f"ref:{pk}", gname, out_dir, n))
        print(f"  {gname} -> ref:{pk}  ({n} bundles)  {out_dir}")
    print(f"wrote {len(made)} K-run dirs under {args.out_root}/ (tag {args.tag})")


if __name__ == "__main__":
    main()
