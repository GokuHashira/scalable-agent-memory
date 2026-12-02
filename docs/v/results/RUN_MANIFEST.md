# Run manifest (v-nexus @ 0fab968)

Models for every row: embedder Qwen/Qwen3-Embedding-0.6B; reader Qwen/Qwen3-8B (non-thinking, greedy); judge openai/gpt-oss-20b (reasoning low); memory-system writer Qwen/Qwen3-8B (temperature 0). vLLM 0.11.0, torch 2.8.0+cu128. `questions` = in the dataset; `bundles` = retrieved; `answered` = read; failures are counted, never dropped.

| run | dataset | questions | bundles | answered | reader failures | judged | empty verdicts | hardware | task |
|---|---|---|---|---|---|---|---|---|---|
| allmem-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 |  | 45_eval_allmem |
| allmem_k20-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 |  | 45_eval_allmem_k20 |
| amem-lme_m_20 | lme_m_20 | 20 | 11 | 0 | 0 | 0 | 0 |  |  |
| amem_direct-lme_m_20 | lme_m_20 | 20 | 11 | 0 | 0 | 0 | 0 |  |  |
| attnhead-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan43 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680460) | 65_eval_attnhead_hay_kall |
| attnhead-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | cml21 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682464) | 65_eval_attnhead_lme_m_20 |
| attnhead-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 65_eval_attnhead_lme_s |
| attnhead-lme_s_poison_early | lme_s_poison_early | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| attnhead-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| attnhead-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | cml23 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682465) | 65_eval_attnhead_locomo |
| bm25-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 52_hay_eval_k0_bm25 |
| bm25-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 52_hay_eval_k100_bm25 |
| bm25-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_bm25-hay_k200-seed0-warm |
| bm25-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 100 | 0 | 100 | 0 | tron23 (NVIDIA RTX A4000, Slurm job 8680454) | 52_hay_eval_k25_bm25 |
| bm25-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679716) | 52_hay_eval_k50_bm25 |
| bm25-hay_kall-seed0-warm | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan39 (NVIDIA RTX A4000, Slurm job 8680461) | 52_hay_eval_kall_bm25 |
| bm25-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 20_eval_lme_m_20_bm25 |
| bm25-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679718) | 21_eval_lme_s_bm25 |
| bm25-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bm25-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bm25-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bm25-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bm25-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 69_eval_prune_bm25 |
| bm25-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan46 (NVIDIA H200, Slurm job 8679719) | 22_eval_locomo_bm25 |
| bounded-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 52_hay_eval_k0_bounded |
| bounded-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 52_hay_eval_k100_bounded |
| bounded-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_bounded-hay_k200-seed0-warm |
| bounded-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 100 | 0 | 100 | 0 | tron14 (NVIDIA RTX A4000, Slurm job 8680459) | 52_hay_eval_k25_bounded |
| bounded-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679718) | 52_hay_eval_k50_bounded |
| bounded-hay_kall-seed0-warm | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | cml22 (NVIDIA RTX A4000, Slurm job 8680489) | 52_hay_eval_kall_bounded |
| bounded-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 20_eval_lme_m_20_bounded |
| bounded-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 21_eval_lme_s_bounded |
| bounded-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bounded-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| bounded-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| bounded-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| bounded-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 69_eval_prune_bounded |
| bounded-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 22_eval_locomo_bounded |
| dense-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 52_hay_eval_k0_dense |
| dense-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 52_hay_eval_k100_dense |
| dense-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_dense-hay_k200-seed0-warm |
| dense-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 52_hay_eval_k25_dense |
| dense-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_dense-hay_k50-seed0-warm |
| dense-hay_kall-seed0-warm | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | cml22 (NVIDIA RTX A4000, Slurm job 8680489) | 52_hay_eval_kall_dense |
| dense-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan46 (NVIDIA H200, Slurm job 8679719) | 20_eval_lme_m_20_dense |
| dense-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 21_eval_lme_s_dense |
| dense-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| dense-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682300) | 83_robust_late |
| dense-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| dense-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| dense-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 69_eval_prune_dense |
| dense-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 1 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679714) | 22_eval_locomo_dense |
| hybrid-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 52_hay_eval_k0_hybrid |
| hybrid-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 100 | 0 | 100 | 0 | tron22 (NVIDIA RTX A4000, Slurm job 8680456) | 52_hay_eval_k100_hybrid |
| hybrid-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_hybrid-hay_k200-seed0-warm |
| hybrid-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_hybrid-hay_k25-seed0-warm |
| hybrid-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 100 | 0 | 100 | 0 |  | 25_rejudge_hybrid-hay_k50-seed0-warm |
| hybrid-hay_kall-seed0-warm | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | cml17 (NVIDIA RTX A4000, Slurm job 8680457) | 52_hay_eval_kall_hybrid |
| hybrid-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 20_eval_lme_m_20_hybrid |
| hybrid-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680501) | 21_eval_lme_s_hybrid |
| hybrid-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| hybrid-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| hybrid-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 470 | 0 | 470 | 1 |  |  |
| hybrid-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| hybrid-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | cml21 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682464) | 69_eval_prune_hybrid |
| hybrid-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 22_eval_locomo_hybrid |
| mem0-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 |  | 46_eval_mem0 |
| one_hop-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-hay_kall-seed0-warm | hay_kall | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron56 (NVIDIA RTX A5000, Slurm job 8679721) | 20_eval_lme_m_20_one_hop |
| one_hop-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 21_eval_lme_s_one_hop |
| one_hop-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| one_hop-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| one_hop-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 0 | 0 | 0 | 0 |  |  |
| one_hop-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 22_eval_locomo_one_hop |
| robust_dense-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan44 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682486) | 83_robust_clean |
| robust_dense-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682300) | 83_robust_late |
| rt_both-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 56_eval_rt_both_hay_kall |
| rt_both-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_both_lme_m_20 |
| rt_both-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 56_eval_rt_both_lme_s |
| rt_both-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 56_eval_rt_both_locomo |
| rt_expand-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_expand_hay_kall |
| rt_expand-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_expand_lme_m_20 |
| rt_expand-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_expand_lme_s |
| rt_expand-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_expand_locomo |
| rt_hybrid-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_hybrid_hay_kall |
| rt_hybrid-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_hybrid_lme_m_20 |
| rt_hybrid-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8680460) | 56_eval_rt_hybrid_lme_s |
| rt_hybrid-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_hybrid_locomo |
| rt_rerank-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | cml17 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680457) | 56_eval_rt_rerank_hay_kall |
| rt_rerank-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron22 (NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_rerank_lme_m_20 |
| rt_rerank-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | tron22 (NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_rerank_lme_s |
| rt_rerank-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680501) | 56_eval_rt_rerank_locomo |
| rt_rerank_d10-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 67_eval_rt_rerank_d10_lme_s |
| rt_rerank_d10-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | cml17 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680457) | 67_eval_rt_rerank_d10_locomo |
| rt_rerank_d20-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | cml25 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682468) | 67_eval_rt_rerank_d20_lme_s |
| rt_rerank_d20-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 67_eval_rt_rerank_d20_locomo |
| rt_rerank_d80-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 67_eval_rt_rerank_d80_lme_s |
| rt_rerank_d80-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 67_eval_rt_rerank_d80_locomo |
| shrinkhead10-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682304) | 81_eval_shrinkhead10_hay_kall |
| shrinkhead10-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 81_eval_shrinkhead10_lme_s |
| shrinkhead10-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 81_eval_shrinkhead10_lme_s_poison_late |
| shrinkhead10-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | cml25 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682468) | 81_eval_shrinkhead10_locomo |
| shrinkhead3-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682303) | 81_eval_shrinkhead3_hay_kall |
| shrinkhead3-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682300) | 81_eval_shrinkhead3_lme_s |
| shrinkhead3-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan42 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682484) | 81_eval_shrinkhead3_lme_s_poison_late |
| shrinkhead3-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 81_eval_shrinkhead3_locomo |
| shrinkhead5-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682305) | 81_eval_shrinkhead5_hay_kall |
| shrinkhead5-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan36 (NVIDIA RTX A5000, Slurm job 8682306) | 81_eval_shrinkhead5_lme_s |
| shrinkhead5-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan44 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682486) | 81_eval_shrinkhead5_lme_s_poison_late |
| shrinkhead5-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 81_eval_shrinkhead5_locomo |
| shrinkhyb10-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 81_eval_shrinkhyb10_hay_kall |
| shrinkhyb10-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan36 (NVIDIA RTX A5000, Slurm job 8682299) | 81_eval_shrinkhyb10_lme_s |
| shrinkhyb10-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | cml23 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682465) | 81_eval_shrinkhyb10_lme_s_poison_late |
| shrinkhyb10-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 81_eval_shrinkhyb10_locomo |
| shrinkhyb3-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 81_eval_shrinkhyb3_hay_kall |
| shrinkhyb3-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 81_eval_shrinkhyb3_lme_s |
| shrinkhyb3-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 81_eval_shrinkhyb3_lme_s_poison_late |
| shrinkhyb3-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682303) | 81_eval_shrinkhyb3_locomo |
| shrinkhyb5-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 81_eval_shrinkhyb5_hay_kall |
| shrinkhyb5-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682305) | 81_eval_shrinkhyb5_lme_s |
| shrinkhyb5-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan43 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8684307) | 81_eval_shrinkhyb5_lme_s_poison_late |
| shrinkhyb5-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682304) | 81_eval_shrinkhyb5_locomo |
| summary_first-hay_k0-seed0-warm | hay_k0 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-hay_k100-seed0-warm | hay_k100 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-hay_k200-seed0-warm | hay_k200 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-hay_k25-seed0-warm | hay_k25 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-hay_k50-seed0-warm | hay_k50 | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-hay_kall-seed0-warm | hay_kall | 100 | 100 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lme_m_20-seed0-warm | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan46 (NVIDIA H200, Slurm job 8679719) | 20_eval_lme_m_20_summary_first |
| summary_first-lme_s-seed0-warm | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | cml17 (NVIDIA RTX A4000, Slurm job 8680457) | 21_eval_lme_s_summary_first |
| summary_first-lme_s_poison_early-seed0-warm | lme_s_poison_early | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| summary_first-lme_s_poison_late-seed0-warm | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  |  |
| summary_first-lme_s_poison_late_asst-seed0-warm | lme_s_poison_late_asst | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lme_s_poison_late_x3-seed0-warm | lme_s_poison_late_x3 | 470 | 470 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 0 | 0 | 0 | 0 |  |  |
| summary_first-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 22_eval_locomo_summary_first |
| usc-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 82_usc_lme_s |
| usc-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 82_usc_locomo |
| vref_bm25_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_dense_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_hybrid_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_hybrid_lme_s_qwen_b1024 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 31_eval_vref_hybrid_lme_s_qwen_b1024 |
| vref_hybrid_lme_s_qwen_b256 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679714) | 31_eval_vref_hybrid_lme_s_qwen_b256 |
| vref_hybrid_lme_s_qwen_b4096 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan46 (NVIDIA H200, Slurm job 8679719) | 31_eval_vref_hybrid_lme_s_qwen_b4096 |
| vref_hybrid_lme_s_qwen_b512 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 31_eval_vref_hybrid_lme_s_qwen_b512 |
| vref_hybrid_lme_s_qwen_b8192 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 31_eval_vref_hybrid_lme_s_qwen_b8192 |

## Commands

- `allmem-lme_m_20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/merge_memsys.py --runs /fs/nexus-projects/megascenesdata/mem27_v/runs --histories /fs/nexus-projects/megascenesdata/mem27_v/data/lme_m_20_h/histories.txt > /dev/null ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/allmem-lme_m_20`
- `allmem_k20-lme_m_20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/merge_memsys.py --runs /fs/nexus-projects/megascenesdata/mem27_v/runs --histories /fs/nexus-projects/megascenesdata/mem27_v/data/lme_m_20_h/histories.txt > /dev/null ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/allmem_k20-lme_m_20`
- `attnhead-hay_kall`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/attnhead-hay_kall`
- `attnhead-lme_m_20`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/attnhead-lme_m_20`
- `attnhead-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/attnhead-lme_s`
- `attnhead-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/attnhead-locomo`
- `bm25-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/bm25-hay_k0-seed0-warm`
- `bm25-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/bm25-hay_k100-seed0-warm`
- `bm25-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/bm25-hay_k200-seed0-warm`
- `bm25-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k25 configs/prompts/reader.txt all '' runs/bm25-hay_k25-seed0-warm`
- `bm25-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k50 configs/prompts/reader.txt all '' runs/bm25-hay_k50-seed0-warm`
- `bm25-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/bm25-hay_kall-seed0-warm`
- `bm25-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/bm25-lme_m_20-seed0-warm`
- `bm25-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/bm25-lme_s-seed0-warm`
- `bm25-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/bm25-lme_s_useronly-seed0-warm`
- `bm25-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/bm25-locomo-seed0-warm`
- `bounded-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/bounded-hay_k0-seed0-warm`
- `bounded-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/bounded-hay_k100-seed0-warm`
- `bounded-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/bounded-hay_k200-seed0-warm`
- `bounded-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k25 configs/prompts/reader.txt all '' runs/bounded-hay_k25-seed0-warm`
- `bounded-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k50 configs/prompts/reader.txt all '' runs/bounded-hay_k50-seed0-warm`
- `bounded-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/bounded-hay_kall-seed0-warm`
- `bounded-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/bounded-lme_m_20-seed0-warm`
- `bounded-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/bounded-lme_s-seed0-warm`
- `bounded-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/bounded-lme_s_useronly-seed0-warm`
- `bounded-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/bounded-locomo-seed0-warm`
- `dense-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/dense-hay_k0-seed0-warm`
- `dense-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/dense-hay_k100-seed0-warm`
- `dense-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/dense-hay_k200-seed0-warm`
- `dense-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k25 configs/prompts/reader.txt all '' runs/dense-hay_k25-seed0-warm`
- `dense-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k50 "" runs/dense-hay_k50-seed0-warm`
- `dense-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/dense-hay_kall-seed0-warm`
- `dense-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/dense-lme_m_20-seed0-warm`
- `dense-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/dense-lme_s-seed0-warm`
- `dense-lme_s_poison_late-seed0-warm`: `url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching) ; $PY_MAIN $B/nexus/novel_robust.py --run runs/dense-lme_s_poison_late-seed0-warm --data data/lme_s_poison_late --endpoint $url --out runs/robust_dense-lme_s_poison_late ; stop_vllm ; bash $B/nexus/t_rejudge.sh lme_s_poison_late "" runs/robust_dense-lme_s_poison_late ; stop_vllm ; R=runs/robust_dense-lme_s_poison_late ; `
- `dense-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/dense-lme_s_useronly-seed0-warm`
- `dense-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/dense-locomo-seed0-warm`
- `hybrid-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/hybrid-hay_k0-seed0-warm`
- `hybrid-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/hybrid-hay_k100-seed0-warm`
- `hybrid-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/hybrid-hay_k200-seed0-warm`
- `hybrid-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k25 "" runs/hybrid-hay_k25-seed0-warm`
- `hybrid-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k50 "" runs/hybrid-hay_k50-seed0-warm`
- `hybrid-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/hybrid-hay_kall-seed0-warm`
- `hybrid-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/hybrid-lme_m_20-seed0-warm`
- `hybrid-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/hybrid-lme_s-seed0-warm`
- `hybrid-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/hybrid-lme_s_useronly-seed0-warm`
- `hybrid-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/hybrid-locomo-seed0-warm`
- `mem0-lme_m_20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/merge_memsys.py --runs /fs/nexus-projects/megascenesdata/mem27_v/runs --histories /fs/nexus-projects/megascenesdata/mem27_v/data/lme_m_20_h/histories.txt > /dev/null ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/mem0-lme_m_20`
- `one_hop-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/one_hop-lme_m_20-seed0-warm`
- `one_hop-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/one_hop-lme_s-seed0-warm`
- `one_hop-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/one_hop-locomo-seed0-warm`
- `robust_dense-lme_s`: `url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching) ; $PY_MAIN $B/nexus/novel_robust.py --run runs/dense-lme_s-seed0-warm --data data/lme_s --endpoint $url --out runs/robust_dense-lme_s ; stop_vllm ; bash $B/nexus/t_rejudge.sh lme_s "" runs/robust_dense-lme_s`
- `robust_dense-lme_s_poison_late`: `url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 12288 --enable-prefix-caching) ; $PY_MAIN $B/nexus/novel_robust.py --run runs/dense-lme_s_poison_late-seed0-warm --data data/lme_s_poison_late --endpoint $url --out runs/robust_dense-lme_s_poison_late ; stop_vllm ; bash $B/nexus/t_rejudge.sh lme_s_poison_late "" runs/robust_dense-lme_s_poison_late ; stop_vllm ; R=runs/robust_dense-lme_s_poison_late ; `
- `rt_both-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_both-hay_kall`
- `rt_both-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_both-lme_m_20`
- `rt_both-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_both-lme_s`
- `rt_both-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_both-locomo`
- `rt_expand-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_expand-hay_kall`
- `rt_expand-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_expand-lme_m_20`
- `rt_expand-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_expand-lme_s`
- `rt_expand-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_expand-locomo`
- `rt_hybrid-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_hybrid-hay_kall`
- `rt_hybrid-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_hybrid-lme_m_20`
- `rt_hybrid-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_hybrid-lme_s`
- `rt_hybrid-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_hybrid-locomo`
- `rt_rerank-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_rerank-hay_kall`
- `rt_rerank-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_rerank-lme_m_20`
- `rt_rerank-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank-lme_s`
- `rt_rerank-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank-locomo`
- `rt_rerank_d10-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d10-lme_s`
- `rt_rerank_d10-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d10-locomo`
- `rt_rerank_d20-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d20-lme_s`
- `rt_rerank_d20-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d20-locomo`
- `rt_rerank_d80-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d80-lme_s`
- `rt_rerank_d80-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d80-locomo`
- `shrinkhead10-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhead10-hay_kall`
- `shrinkhead10-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhead10-lme_s`
- `shrinkhead10-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhead10-lme_s_poison_late`
- `shrinkhead10-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhead10-locomo`
- `shrinkhead3-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhead3-hay_kall`
- `shrinkhead3-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhead3-lme_s`
- `shrinkhead3-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhead3-lme_s_poison_late`
- `shrinkhead3-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhead3-locomo`
- `shrinkhead5-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhead5-hay_kall`
- `shrinkhead5-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhead5-lme_s`
- `shrinkhead5-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhead5-lme_s_poison_late`
- `shrinkhead5-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhead5-locomo`
- `shrinkhyb10-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhyb10-hay_kall`
- `shrinkhyb10-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhyb10-lme_s`
- `shrinkhyb10-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhyb10-lme_s_poison_late`
- `shrinkhyb10-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhyb10-locomo`
- `shrinkhyb3-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhyb3-hay_kall`
- `shrinkhyb3-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhyb3-lme_s`
- `shrinkhyb3-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhyb3-lme_s_poison_late`
- `shrinkhyb3-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhyb3-locomo`
- `shrinkhyb5-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/shrinkhyb5-hay_kall`
- `shrinkhyb5-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/shrinkhyb5-lme_s`
- `shrinkhyb5-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_poison_late configs/prompts/reader.txt all '' runs/shrinkhyb5-lme_s_poison_late`
- `shrinkhyb5-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/shrinkhyb5-locomo`
- `summary_first-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/summary_first-lme_m_20-seed0-warm`
- `summary_first-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/summary_first-lme_s-seed0-warm`
- `summary_first-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/summary_first-locomo-seed0-warm`
- `usc-lme_s`: `url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 8192 --enable-prefix-caching) ; $PY_MAIN $B/nexus/novel_usc.py --runs runs --data data/lme_s --plans dense-lme_s-seed0-warm hybrid-lme_s-seed0-warm bounded-lme_s-seed0-warm one_hop-lme_s-seed0-warm rt_rerank-lme_s rt_both-lme_s attnhead-lme_s --endpoint $url --out runs/usc-lme_s ; stop_vllm ; bash $B/nexus/t_rejudge.sh lme_s "" runs/usc-lme_s`
- `usc-locomo`: `url=$(start_vllm Qwen/Qwen3-8B $SLOT_PORT 0.80 8192 --enable-prefix-caching) ; $PY_MAIN $B/nexus/novel_usc.py --runs runs --data data/locomo --plans dense-locomo-seed0-warm hybrid-locomo-seed0-warm bounded-locomo-seed0-warm one_hop-locomo-seed0-warm rt_rerank-locomo rt_both-locomo attnhead-locomo --endpoint $url --out runs/usc-locomo ; stop_vllm ; bash $B/nexus/t_rejudge.sh locomo "" runs/usc-loco`
- `vref_bm25_lme_s_qwen`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; MEM27_EMB_BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY_MAIN scripts/vref_retrieve.py --data data/lme_s --tag lme_s_qwen --emb runs/_emb/qwen3_emb_0.6b \ ;   --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 ; $PY_MAIN scripts/pa`
- `vref_dense_lme_s_qwen`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; MEM27_EMB_BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY_MAIN scripts/vref_retrieve.py --data data/lme_s --tag lme_s_qwen --emb runs/_emb/qwen3_emb_0.6b \ ;   --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 ; $PY_MAIN scripts/pa`
- `vref_hybrid_lme_s_qwen`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; MEM27_EMB_BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY_MAIN scripts/vref_retrieve.py --data data/lme_s --tag lme_s_qwen --emb runs/_emb/qwen3_emb_0.6b \ ;   --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 ; $PY_MAIN scripts/pa`
- `vref_hybrid_lme_s_qwen_b1024`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b1024`
- `vref_hybrid_lme_s_qwen_b256`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b256`
- `vref_hybrid_lme_s_qwen_b4096`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b4096`
- `vref_hybrid_lme_s_qwen_b512`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b512`
- `vref_hybrid_lme_s_qwen_b8192`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b8192`
