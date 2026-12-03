# V8: memory systems on LongMemEval_M-20

20 test questions, one ~5,000-turn history each (96,968 turns in all). Same reader (Qwen3-8B), judge
(gpt-oss-20b), 2,048-token / 20-result budget as every other row. Writer for the memory systems: Qwen3-8B,
temperature 0. Δ is paired against dense; 95% bootstrap intervals (10,000 resamples). With 20 questions one
question is 5 points, so read this as a cost measurement with a sanity check on accuracy.

Produced by `experiments/nexus/report_memsys_m.py` (run from the Nexus base directory). The A-Mem rows use the
14 histories finished and scored by Dec 2 evening (runs `amem_p14-lme_m_20`, `amem_direct_p14-lme_m_20`); the
other 6 are still building (16 of 20 built at 21:00 on Dec 2). On these 14 questions dense, All-Mem and Mem0 answer
9, 9 and 6. With 14 questions the A-Mem intervals reach zero.

| run | n | accuracy | Δ vs dense [95% CI] | bundle tokens | turn recall@20 | all gold sessions in bundle |
|---|---|---|---|---|---|---|
| dense | 20 | 70.0 | | 1,395 | 0.814 | 0.88 |
| hybrid | 20 | 45.0 | −25.0 [−45.0, −5.0] | 1,787 | 0.814 | 0.82 |
| BM25 | 20 | 65.0 | −5.0 [−15.0, +0.0] | 1,775 | 0.657 | 0.82 |
| read-time expansion + rerank (rt_both) | 20 | 55.0 | −15.0 [−30.0, +0.0] | 1,785 | 0.922 | 0.88 |
| All-Mem, paper setting (10 anchors; 20 anchors: 65.0, −5.0 [−15, +0]) | 20 | 70.0 | +0.0 [−15.0, +15.0] | 934 | 0.784 | 0.82 |
| Mem0 | 20 | 55.0 | −15.0 [−30.0, +0.0] | 632 | 0.794 | 0.88 |
| A-Mem, 14 of 20 histories (dense 9 of 14 on the same questions) | 14 | 42.9 | −21.4 [−42.9, +0.0] | 1,822 | 0.542 | 0.67 |
| A-Mem, direct hits only, same 14 | 14 | 50.0 | −14.3 [−35.7, +0.0] | 1,831 | 0.500 | 0.67 |

Accuracy by question type (correct / n):

| type | n | dense | All-Mem | Mem0 |
|---|---|---|---|---|
| temporal-reasoning | 6 | 3 | 3 | 2 |
| multi-session | 5 | 4 | 4 | 2 |
| knowledge-update | 3 | 3 | 3 | 3 |
| single-session-user | 3 | 2 | 2 | 2 |
| single-session-assistant | 2 | 2 | 2 | 2 |
| single-session-preference | 1 | 0 | 0 | 0 |

Writer cost (all 20 histories unless noted):

| system | LLM calls / turn | writer tokens / turn | embedded texts / turn | LLM seconds / turn | writer tokens / history | build GPU-hours, all histories |
|---|---|---|---|---|---|---|
| dense | 0 | 0 | 1.00 | 0 | 0 | embedding only |
| All-Mem | 0.085 | 119 | 1.00 | 0.10 | 0.58M | 2.4 |
| Mem0 | 1.00 | 9,540 | 12.03 | 4.74 | 46.3M | 167.7 |
| A-Mem (14 histories so far) | 2.00 | 3,088 | 26.41 | 11.11 | 15.0M | 225.8 (14 histories) |

Mem0 dropped or failed to apply 0.8% of its writer responses (786 failed adds, 821 dropped responses out of
96,967 calls). All 20 Mem0 answers have a judge verdict.
