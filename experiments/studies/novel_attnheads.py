"""N4 (new experiment): does the reader already know where the memory is? Memory-retrieval heads in Qwen3-8B.

For every question we show the reader (Qwen3-8B, the frozen reader) the hybrid top-K candidate turns as numbered
excerpts, followed by the question, and run ONE forward pass (no generation). For every layer and head we record
how much attention the question tokens pay to each excerpt. This script only extracts those scores; the
analysis (head selection on dev, reranking, poison detection) is in novel_attnheads_analyze.py.

Memory-light capture: the model is loaded with the "eager" attention path, whose function is replaced by one that
computes the layer output with fused SDPA and, separately, softmax attention for the question rows only, summed
into per-excerpt mass on the fly. No L x L attention matrix is kept.

  python novel_attnheads.py --data data/lme_s --emb runs/_emb/qwen_lme_s --out runs/attn_lme_s --k 30
  -> <out>/scores.npz  (per question: [layers, heads, K] attention mass, candidate ids, gold flags)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path[:0] = ["src", ".", "scripts"]
from mem27.eval.common import NoteIndex  # noqa: E402
from mem27.eval.embed import EmbCache  # noqa: E402
from mem27.records import Question, read_jsonl  # noqa: E402
from harness_ref_retrieve import rrf, tok  # noqa: E402

PROMPT = ("Here are numbered excerpts from a person's past conversations, each with its date and speaker.\n\n"
          "{excerpts}\n\n")
QUERY = ("Question (asked on {date}): {question}\n"
         "Which excerpts contain the information needed to answer the question?")


class Capture:
    active = False
    qs = qe = 0
    span_mat: torch.Tensor | None = None  # [L, K] one-hot excerpt membership (float32)
    out: dict[int, np.ndarray] = {}


def install_capture():
    import transformers.models.qwen3.modeling_qwen3 as mq

    def attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        k = mq.repeat_kv(key, module.num_key_value_groups)
        v = mq.repeat_kv(value, module.num_key_value_groups)
        mask = attention_mask[:, :, :, : k.shape[-2]] if attention_mask is not None else None
        out = F.scaled_dot_product_attention(query, k, v, attn_mask=mask, scale=scaling,
                                             is_causal=mask is None and query.shape[-2] > 1)
        if Capture.active:
            rows = query[:, :, Capture.qs:Capture.qe].float()
            w = torch.matmul(rows, k.float().transpose(2, 3)) * scaling  # [1, H, Tq, L]
            if mask is not None:
                w = w + mask[:, :, Capture.qs:Capture.qe].float()
            w = torch.softmax(w, dim=-1)[0].sum(1)  # [H, L]
            sm = Capture.span_mat.to(w.device)
            Capture.out[module.layer_idx] = (w @ sm).cpu().numpy() / (Capture.qe - Capture.qs)  # [H, K]
        return out.transpose(1, 2).contiguous(), None

    mq.eager_attention_forward = attn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=30)
    ap.add_argument("--words", type=int, default=64, help="excerpt length cap in words")
    ap.add_argument("--query-prefix", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = read_jsonl(data / "questions.jsonl", Question)[: a.limit]
    idx = NoteIndex(data / "notes.jsonl", keep_text=True, histories={q.history_id for q in qs})
    turns = {h: [n for n in ids if idx.meta[n][2] >= 0] for h, ids in idx.by_history.items()}

    # hybrid candidates (BM25 + Qwen3 dense, RRF k=60), same as the read-time experiment
    emb = EmbCache(a.emb, model_name="Qwen/Qwen3-Embedding-0.6B", max_seq_length=2048)
    print("[embed]", emb.add([idx.text[n] for ids in turns.values() for n in ids]), flush=True)
    from rank_bm25 import BM25Okapi

    cands, hybrid100 = {}, {}
    qv = emb.encode([a.query_prefix + q.question for q in qs]).astype(np.float32)
    for q, v in zip(qs, qv):
        ids = turns[q.history_id]
        s = BM25Okapi([tok(idx.text[n]) or ["_"] for n in ids]).get_scores(tok(q.question) or ["_"])
        b = [ids[i] for i in np.argsort(-s, kind="stable")[:100]]
        d = emb.get([idx.text[n] for n in ids]).astype(np.float32) @ v
        dl = [ids[i] for i in np.argsort(-d, kind="stable")[:100]]
        fused = [n for n, _ in rrf([b, dl])]
        hybrid100[q.question_id] = fused[:100]
        cands[q.question_id] = fused[: a.k]
    emb._model = None
    torch.cuda.empty_cache()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    install_capture()
    tokzr = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="eager",
                                                 device_map="auto")
    model.eval()
    nl, nh = model.config.num_hidden_layers, model.config.num_attention_heads
    rec = {"qid": [], "scores": [], "cands": [], "gold": [], "seq_len": []}
    t0 = time.time()
    for qi, q in enumerate(qs):
        c = cands[q.question_id]
        parts, spans = [], []
        for i, n in enumerate(c, 1):
            words = idx.text[n].split()
            text = " ".join(words[: a.words]) + (" ..." if len(words) > a.words else "")
            date = (idx.meta[n][5] or idx.meta[n][4] or "")[:16]
            parts.append(f"[{i}] ({date}, {idx.meta[n][3]}) {text}")
        body = PROMPT.format(excerpts="\n".join(parts))
        user = body + QUERY.format(date=(q.question_date or "")[:10], question=q.question)
        full = tokzr.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        off0 = full.index(body)
        enc = tokzr(full, add_special_tokens=False, return_offsets_mapping=True, return_tensors="pt")
        offs = enc["offset_mapping"][0].tolist()
        L = len(offs)
        sm = torch.zeros(L, len(c))
        pos = off0
        for j, p in enumerate(parts):
            st = full.index(p, pos)
            en = st + len(p)
            pos = en
            for t, (s0, s1) in enumerate(offs):
                if s0 < en and s1 > st:
                    sm[t, j] = 1.0
        qstart = full.index("Question (asked on", off0)
        Capture.qs = next(t for t, (s0, s1) in enumerate(offs) if s1 > qstart)
        Capture.qe = L
        Capture.span_mat = sm
        Capture.out = {}
        Capture.active = True
        with torch.no_grad():
            model(input_ids=enc["input_ids"].to(model.device), use_cache=False)
        Capture.active = False
        arr = np.stack([Capture.out[l] for l in range(nl)]).astype(np.float16)  # [layers, heads, K]
        gold = set(q.gold_note_ids)
        rec["qid"].append(q.question_id)
        rec["scores"].append(arr)
        rec["cands"].append(c + [""] * (a.k - len(c)))
        rec["gold"].append([n in gold for n in c] + [False] * (a.k - len(c)))
        rec["seq_len"].append(L)
        if qi % 50 == 0:
            print(f"[attn] {qi}/{len(qs)} L={L} {time.time() - t0:.0f}s", flush=True)
    K = a.k
    scores = np.stack([np.pad(s, ((0, 0), (0, 0), (0, K - s.shape[-1]))) for s in rec["scores"]])
    np.savez_compressed(out / "scores.npz", qid=np.array(rec["qid"]), scores=scores, cands=np.array(rec["cands"]),
                        gold=np.array(rec["gold"]), seq_len=np.array(rec["seq_len"]))
    (out / "hybrid100.json").write_text(json.dumps(hybrid100))
    (out / "meta.json").write_text(json.dumps({"data": str(data), "k": K, "words": a.words, "layers": nl, "heads": nh,
                                               "model": a.model, "questions": len(qs),
                                               "seconds": time.time() - t0}, indent=2))
    print(f"wrote {out}/scores.npz ({len(qs)} questions, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
