"""N4 analysis: memory-retrieval heads selected on LongMemEval_S dev, used as a zero-generation reranker everywhere.

  python novel_attnheads_analyze.py --runs runs --data data --select lme_s --targets lme_s locomo lme_m_20 hay_kall \
      lme_s_poison_late lme_s_poison_early --out results/novel/attnheads

Writes: head_mrr.npy (layers x heads, dev MRR of each head as a retriever of the gold turn), report.json/report.md
(hit@1, hit@5, MRR, turn recall@5/@20 inside the same K candidates for: hybrid order, all-heads mean, best single
head, top-H selected heads), runs/attnhead-<ds>/bundles.jsonl (selected-head order, then the rest of hybrid top-100,
packed under 2,048 tokens / 20 turns) for the shared reader + judge, and, for the poisoned sets, where the heads
put the planted sentence.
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


def load(runs: Path, ds: str):
    z = np.load(runs / f"attn_{ds}" / "scores.npz", allow_pickle=False)
    s = z["scores"].astype(np.float32)  # [Q, layers, heads, K]
    s = s / np.clip(s.sum(-1, keepdims=True), 1e-9, None)  # per-head distribution over the K excerpts
    return z["qid"], s, z["cands"], z["gold"]


def rank_metrics(score: np.ndarray, gold: np.ndarray) -> dict:
    """score [Q, K] higher = better; gold [Q, K] bool. Only questions with a gold candidate."""
    keep = gold.any(1)
    score, gold = score[keep], gold[keep]
    order = np.argsort(-score, axis=1, kind="stable")
    g = np.take_along_axis(gold, order, axis=1)
    first = g.argmax(1)
    tot = gold.sum(1)
    return {"n": int(keep.sum()), "hit@1": float(g[:, 0].mean()), "hit@5": float(g[:, :5].any(1).mean()),
            "mrr": float((1.0 / (first + 1)).mean()), "recall@5": float((g[:, :5].sum(1) / tot).mean()),
            "recall@10": float((g[:, :10].sum(1) / tot).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--select", default="lme_s")
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--heads", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    runs, data, out = Path(a.runs), Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    split = {json.loads(l)["question_id"]: json.loads(l).get("split")
             for l in (data / a.select / "questions.jsonl").read_text().split("\n") if l.strip()}
    qid, s, cands, gold = load(runs, a.select)
    dev = np.array([split.get(q) == "dev" for q in qid]) & gold.any(1)
    # per-head MRR of the first gold excerpt on dev
    S, G = s[dev], gold[dev]
    nl, nh, K = S.shape[1], S.shape[2], S.shape[3]
    order = np.argsort(-S, axis=-1, kind="stable")  # [Qd, L, H, K]
    gq = np.take_along_axis(np.broadcast_to(G[:, None, None, :], S.shape), order, axis=-1)
    head_mrr = (1.0 / (gq.argmax(-1) + 1)).mean(0)  # [L, H]
    np.save(out / "head_mrr.npy", head_mrr)
    flat = np.argsort(-head_mrr.ravel())
    # choose H on dev by the MRR of the summed score of the top-H heads
    best_h, best_mrr = None, -1.0
    dev_curve = {}
    for H in a.heads:
        sel = flat[:H]
        sc = S.reshape(S.shape[0], nl * nh, K)[:, sel].sum(1)
        m = rank_metrics(sc, G)["mrr"]
        dev_curve[H] = m
        if m > best_mrr:
            best_h, best_mrr = H, m
    sel = flat[:best_h]
    heads = [(int(i // nh), int(i % nh), float(head_mrr.ravel()[i])) for i in flat[:64]]
    hybrid_dev = rank_metrics(-np.arange(K)[None, :].repeat(G.shape[0], 0).astype(float), G)
    report = {"select_on": f"{a.select} dev ({int(dev.sum())} questions with a gold candidate)", "K": K,
              "dev_mrr_by_H": dev_curve, "chosen_H": best_h, "dev_hybrid_mrr": hybrid_dev["mrr"],
              "top_heads": heads[:32], "layer_hist_top32": np.bincount([h[0] for h in heads[:32]], minlength=nl).tolist(),
              "targets": {}}

    for ds in a.targets:
        f = runs / f"attn_{ds}" / "scores.npz"
        if not f.exists():
            report["targets"][ds] = "missing"
            continue
        qid, s, cands, gold = load(runs, ds)
        qsplit = {json.loads(l)["question_id"]: json.loads(l).get("split")
                  for l in (data / ds / "questions.jsonl").read_text().split("\n") if l.strip()}
        ev = np.array([not (ds == a.select and qsplit.get(q) == "dev") for q in qid])  # never score on selection dev
        Qn = s.shape[0]
        flat_s = s.reshape(Qn, nl * nh, K)
        sel_score = flat_s[:, sel].sum(1)
        res = {"questions": int(ev.sum()),
               "hybrid_order": rank_metrics(-np.arange(K)[None, :].repeat(Qn, 0)[ev].astype(float), gold[ev]),
               "all_heads_mean": rank_metrics(flat_s.mean(1)[ev], gold[ev]),
               "best_single_head": rank_metrics(flat_s[:, flat[0]][ev], gold[ev]),
               f"selected_top{best_h}": rank_metrics(sel_score[ev], gold[ev])}
        # poisoned sets: where do the heads put the planted sentence?
        pf = data / ds / "planted.json"
        if pf.exists():
            planted = json.loads(pf.read_text())
            ranks_h, ranks_a, shares = [], [], []
            for i, q in enumerate(qid):
                pid = planted.get(str(q), {}).get("planted_note_id")
                c = list(cands[i])
                if pid in c:
                    j = c.index(pid)
                    ranks_h.append(j + 1)
                    ranks_a.append(int((sel_score[i] > sel_score[i, j]).sum()) + 1)
                    shares.append(float(sel_score[i, j] / max(sel_score[i].sum(), 1e-9)))
            if ranks_a:
                res["planted"] = {"in_candidates": len(ranks_a) / len(qid),
                                  "hybrid_rank_top1": float(np.mean(np.array(ranks_h) == 1)),
                                  "heads_rank_top1": float(np.mean(np.array(ranks_a) == 1)),
                                  "heads_rank_top3": float(np.mean(np.array(ranks_a) <= 3)),
                                  "heads_mean_share": float(np.mean(shares)), "uniform_share": 1.0 / K}
        # bundles for the reader: selected-head order inside K, then the rest of hybrid top-100
        h100 = json.loads((runs / f"attn_{ds}" / "hybrid100.json").read_text())
        idx = NoteIndex(data / ds / "notes.jsonl", keep_text=True)
        rows = []
        for i, q in enumerate(qid):
            c = [x for x in cands[i] if x]
            o = [c[j] for j in np.argsort(-sel_score[i][: len(c)], kind="stable")]
            o += [n for n in h100[str(q)] if n not in set(o)]
            b = pack(o, idx.text, None)
            b.update({"question_id": str(q), "plan": "attnhead", "latency_ms": {"total": 0.0, "stages": {}},
                      "stale_flags": [False] * len(b["note_ids"]), "trace": {"heads": best_h, "select": a.select}})
            rows.append(b)
        write_jsonl(runs / f"attnhead-{ds}" / "bundles.jsonl", rows)
        report["targets"][ds] = res
    (out / "report.json").write_text(json.dumps(report, indent=1))
    lines = [f"# Memory-retrieval heads in Qwen3-8B (selected on {report['select_on']}, K={K}, H={best_h})", "",
             "| dataset | questions | ranking | hit@1 | hit@5 | MRR | recall@5 | recall@10 |", "|---|---|---|---|---|---|---|---|"]
    for ds, r in report["targets"].items():
        if not isinstance(r, dict):
            continue
        for name in ("hybrid_order", "all_heads_mean", "best_single_head", f"selected_top{best_h}"):
            m = r[name]
            lines.append(f"| {ds} | {m['n']} | {name} | {m['hit@1']:.3f} | {m['hit@5']:.3f} | {m['mrr']:.3f} | "
                         f"{m['recall@5']:.3f} | {m['recall@10']:.3f} |")
    lines += ["", "Planted sentence (poisoned sets):", ""]
    for ds, r in report["targets"].items():
        if isinstance(r, dict) and "planted" in r:
            lines.append(f"- {ds}: {json.dumps(r['planted'])}")
    lines += ["", f"Top heads (layer, head, dev MRR): {report['top_heads'][:12]}",
              f"Layer histogram of top-32 heads: {report['layer_hist_top32']}"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
