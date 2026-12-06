# Run manifest (v-nexus @ 0fab968)

Models for every row: embedder Qwen/Qwen3-Embedding-0.6B; reader Qwen/Qwen3-8B (non-thinking, greedy); judge openai/gpt-oss-20b (reasoning low); memory-system writer Qwen/Qwen3-8B (temperature 0). vLLM 0.11.0, torch 2.8.0+cu128. `questions` = in the dataset; `bundles` = retrieved; `answered` = read; failures are counted, never dropped.

| run | dataset | questions | bundles | answered | reader failures | judged | empty verdicts | hardware | task |
|---|---|---|---|---|---|---|---|---|---|
| allmem-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 |  | 45_eval_allmem |
| allmem_k20-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 |  | 45_eval_allmem_k20 |
| amem-lme_m_20 | lme_m_20 | 20 | 14 | 0 | 0 | 0 | 0 |  |  |
| amem_direct-lme_m_20 | lme_m_20 | 20 | 14 | 0 | 0 | 0 | 0 |  |  |
| amem_direct_p11-lme_m_20 | lme_m_20 | 20 | 11 | 11 | 0 | 11 | 0 |  | 48_eval_amem_direct_p11 |
| amem_direct_p14-lme_m_20 | lme_m_20 | 20 | 14 | 14 | 0 | 14 | 0 |  | 52_eval_amem_p14 |
| amem_p11-lme_m_20 | lme_m_20 | 20 | 11 | 11 | 0 | 11 | 0 |  | 48_eval_amem_p11 |
| amem_p14-lme_m_20 | lme_m_20 | 20 | 14 | 14 | 0 | 14 | 0 |  | 52_eval_amem_p14 |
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
| bm25-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 470 | 0 | 470 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8682475) | 66_poisonoss_eval_bm25 |
| bm25-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 69_eval_prune_bm25 |
| bm25-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron20 (NVIDIA RTX A4000, Slurm job 8692261) | 58_lmem_eval_lmem_s0 |
| bm25-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron03 (NVIDIA RTX A6000, Slurm job 8684313) | 58_lmem_eval_lmem_s1 |
| bm25-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692237) | 58_lmem_eval_lmem_s2 |
| bm25-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_eval_lmem_s3 |
| bm25-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8680500) | 58_lmem_eval_lmem_s4 |
| bm25-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 58_lmem_eval_lmem_s5 |
| bm25-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_eval_lmem_s6 |
| bm25-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | tron38 (NVIDIA RTX A4000, Slurm job 8692262) | 58_lmem_eval_lmem_s7 |
| bm25-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | tron34 (NVIDIA RTX A4000, Slurm job 8692266) | 58_lmem_eval_lmem_s8 |
| bm25-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | tron32 (NVIDIA RTX A4000, Slurm job 8692264) | 58_lmem_eval_lmem_s9 |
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
| bounded-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 470 | 0 | 470 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 66_poisonoss_eval_bounded |
| bounded-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 69_eval_prune_bounded |
| bounded-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| bounded-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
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
| dense-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 470 | 0 | 470 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 66_poisonoss_eval_dense |
| dense-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 69_eval_prune_dense |
| dense-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron20 (NVIDIA RTX A4000, Slurm job 8692261) | 58_lmem_eval_lmem_s0 |
| dense-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron03 (NVIDIA RTX A6000, Slurm job 8684313) | 58_lmem_eval_lmem_s1 |
| dense-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692237) | 58_lmem_eval_lmem_s2 |
| dense-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_eval_lmem_s3 |
| dense-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8680500) | 58_lmem_eval_lmem_s4 |
| dense-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 58_lmem_eval_lmem_s5 |
| dense-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_eval_lmem_s6 |
| dense-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | tron38 (NVIDIA RTX A4000, Slurm job 8692262) | 58_lmem_eval_lmem_s7 |
| dense-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | tron34 (NVIDIA RTX A4000, Slurm job 8692266) | 58_lmem_eval_lmem_s8 |
| dense-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | tron32 (NVIDIA RTX A4000, Slurm job 8692264) | 58_lmem_eval_lmem_s9 |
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
| hybrid-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 470 | 0 | 470 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 66_poisonoss_eval_hybrid |
| hybrid-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 500 | 0 | 500 | 0 | cml21 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682464) | 69_eval_prune_hybrid |
| hybrid-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron20 (NVIDIA RTX A4000, Slurm job 8692261) | 58_lmem_eval_lmem_s0 |
| hybrid-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron03 (NVIDIA RTX A6000, Slurm job 8684313) | 58_lmem_eval_lmem_s1 |
| hybrid-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692237) | 58_lmem_eval_lmem_s2 |
| hybrid-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_eval_lmem_s3 |
| hybrid-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8680500) | 58_lmem_eval_lmem_s4 |
| hybrid-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 58_lmem_eval_lmem_s5 |
| hybrid-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_eval_lmem_s6 |
| hybrid-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | tron38 (NVIDIA RTX A4000, Slurm job 8692262) | 58_lmem_eval_lmem_s7 |
| hybrid-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | tron34 (NVIDIA RTX A4000, Slurm job 8692266) | 58_lmem_eval_lmem_s8 |
| hybrid-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | tron32 (NVIDIA RTX A4000, Slurm job 8692264) | 58_lmem_eval_lmem_s9 |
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
| one_hop-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| one_hop-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 22_eval_locomo_one_hop |
| robust_dense-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan44 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682486) | 83_robust_clean |
| robust_dense-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 | vulcan35 (NVIDIA RTX A5000, Slurm job 8682300) | 83_robust_late |
| rt_both-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 56_eval_rt_both_hay_kall |
| rt_both-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_both_lme_m_20 |
| rt_both-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 56_eval_rt_both_lme_s |
| rt_both-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 0 | 0 | 0 | 0 |  | 53_rtpoison_eval_rt_both |
| rt_both-lmem_s0 | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron33 (NVIDIA RTX A4000, Slurm job 8692265) | 58_lmem_evalrt_lmem_s0 |
| rt_both-lmem_s1 | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 58_lmem_evalrt_lmem_s1 |
| rt_both-lmem_s2 | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s2 |
| rt_both-lmem_s3 | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_evalrt_lmem_s3 |
| rt_both-lmem_s4 | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s4 |
| rt_both-lmem_s5 | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_evalrt_lmem_s5 |
| rt_both-lmem_s6 | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s6 |
| rt_both-lmem_s7 | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692267) | 58_lmem_evalrt_lmem_s7 |
| rt_both-lmem_s8 | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan24 (NVIDIA RTX A6000, Slurm job 8679840) | 58_lmem_evalrt_lmem_s8 |
| rt_both-lmem_s9 | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692268) | 58_lmem_evalrt_lmem_s9 |
| rt_both-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 56_eval_rt_both_locomo |
| rt_expand-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_expand_hay_kall |
| rt_expand-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_expand_lme_m_20 |
| rt_expand-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_expand_lme_s |
| rt_expand-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_expand_locomo |
| rt_hybrid-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_hybrid_hay_kall |
| rt_hybrid-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 56_eval_rt_hybrid_lme_m_20 |
| rt_hybrid-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 |  | 53_rtpoison_eval_rt_hybrid |
| rt_hybrid-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  | 53_rtpoison_eval_rt_hybrid |
| rt_hybrid-lmem_s0 | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron33 (NVIDIA RTX A4000, Slurm job 8692265) | 58_lmem_evalrt_lmem_s0 |
| rt_hybrid-lmem_s1 | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 58_lmem_evalrt_lmem_s1 |
| rt_hybrid-lmem_s2 | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s2 |
| rt_hybrid-lmem_s3 | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_evalrt_lmem_s3 |
| rt_hybrid-lmem_s4 | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s4 |
| rt_hybrid-lmem_s5 | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_evalrt_lmem_s5 |
| rt_hybrid-lmem_s6 | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s6 |
| rt_hybrid-lmem_s7 | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692267) | 58_lmem_evalrt_lmem_s7 |
| rt_hybrid-lmem_s8 | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan24 (NVIDIA RTX A6000, Slurm job 8679840) | 58_lmem_evalrt_lmem_s8 |
| rt_hybrid-lmem_s9 | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692268) | 58_lmem_evalrt_lmem_s9 |
| rt_hybrid-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 56_eval_rt_hybrid_locomo |
| rt_rerank-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | cml17 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680457) | 56_eval_rt_rerank_hay_kall |
| rt_rerank-lme_m_20 | lme_m_20 | 20 | 20 | 20 | 0 | 20 | 0 | tron22 (NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_rerank_lme_m_20 |
| rt_rerank-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | tron22 (NVIDIA RTX A4000, Slurm job 8680456) | 56_eval_rt_rerank_lme_s |
| rt_rerank-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  | 53_rtpoison_eval_rt_rerank |
| rt_rerank-lmem_s0 | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron33 (NVIDIA RTX A4000, Slurm job 8692265) | 58_lmem_evalrt_lmem_s0 |
| rt_rerank-lmem_s1 | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 58_lmem_evalrt_lmem_s1 |
| rt_rerank-lmem_s2 | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s2 |
| rt_rerank-lmem_s3 | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_evalrt_lmem_s3 |
| rt_rerank-lmem_s4 | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s4 |
| rt_rerank-lmem_s5 | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_evalrt_lmem_s5 |
| rt_rerank-lmem_s6 | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s6 |
| rt_rerank-lmem_s7 | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692267) | 58_lmem_evalrt_lmem_s7 |
| rt_rerank-lmem_s8 | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan24 (NVIDIA RTX A6000, Slurm job 8679840) | 58_lmem_evalrt_lmem_s8 |
| rt_rerank-lmem_s9 | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692268) | 58_lmem_evalrt_lmem_s9 |
| rt_rerank-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680501) | 56_eval_rt_rerank_locomo |
| rt_rerank_d10-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8680502) | 67_eval_rt_rerank_d10_lme_s |
| rt_rerank_d10-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | cml17 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680457) | 67_eval_rt_rerank_d10_locomo |
| rt_rerank_d20-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | cml25 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682468) | 67_eval_rt_rerank_d20_lme_s |
| rt_rerank_d20-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | tron22 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8680456) | 67_eval_rt_rerank_d20_locomo |
| rt_rerank_d80-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 67_eval_rt_rerank_d80_lme_s |
| rt_rerank_d80-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 67_eval_rt_rerank_d80_locomo |
| rt_xrerank-hay_kall | hay_kall | 100 | 100 | 100 | 0 | 100 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8680500) | 61_eval_xrerank_hay_kall |
| rt_xrerank-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 |  | 53_rtpoison_eval_rt_xrerank |
| rt_xrerank-lme_s_poison_late | lme_s_poison_late | 470 | 470 | 470 | 0 | 470 | 0 |  | 53_rtpoison_eval_rt_xrerank |
| rt_xrerank-lmem_s0 | lmem_s0 | 50 | 50 | 50 | 0 | 50 | 0 | tron33 (NVIDIA RTX A4000, Slurm job 8692265) | 58_lmem_evalrt_lmem_s0 |
| rt_xrerank-lmem_s1 | lmem_s1 | 50 | 50 | 50 | 0 | 50 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 58_lmem_evalrt_lmem_s1 |
| rt_xrerank-lmem_s2 | lmem_s2 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s2 |
| rt_xrerank-lmem_s3 | lmem_s3 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan43 (NVIDIA RTX A4000, Slurm job 8692269) | 58_lmem_evalrt_lmem_s3 |
| rt_xrerank-lmem_s4 | lmem_s4 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s4 |
| rt_xrerank-lmem_s5 | lmem_s5 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 58_lmem_evalrt_lmem_s5 |
| rt_xrerank-lmem_s6 | lmem_s6 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 58_lmem_evalrt_lmem_s6 |
| rt_xrerank-lmem_s7 | lmem_s7 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692267) | 58_lmem_evalrt_lmem_s7 |
| rt_xrerank-lmem_s8 | lmem_s8 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan24 (NVIDIA RTX A6000, Slurm job 8679840) | 58_lmem_evalrt_lmem_s8 |
| rt_xrerank-lmem_s9 | lmem_s9 | 50 | 50 | 50 | 0 | 50 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692268) | 58_lmem_evalrt_lmem_s9 |
| rt_xrerank-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan42 (NVIDIA RTX A4000, Slurm job 8692268) | 61_eval_xrerank_locomo |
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
| summary_first-lme_s_poisonoss_late-seed0-warm | lme_s_poisonoss_late | None | 470 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lme_s_useronly-seed0-warm | lme_s_useronly | 500 | 500 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s0-seed0-warm | lmem_s0 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s1-seed0-warm | lmem_s1 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s2-seed0-warm | lmem_s2 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s3-seed0-warm | lmem_s3 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s4-seed0-warm | lmem_s4 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s5-seed0-warm | lmem_s5 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s6-seed0-warm | lmem_s6 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s7-seed0-warm | lmem_s7 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s8-seed0-warm | lmem_s8 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-lmem_s9-seed0-warm | lmem_s9 | 50 | 50 | 0 | 0 | 0 | 0 |  |  |
| summary_first-locomo-seed0-warm | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 22_eval_locomo_summary_first |
| usc-lme_s | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 82_usc_lme_s |
| usc-locomo | locomo | 1986 | 1986 | 1986 | 0 | 1986 | 0 | vulcan38 (NVIDIA RTX A4000+NVIDIA RTX A4000, Slurm job 8682483) | 82_usc_locomo |
| vref_bm25_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_dense_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_dense_lme_s_qwen_b8192 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 63_x3eval_dense_lme_s |
| vref_dense_locomo_qwen | lme_s | 500 | 1986 | 1986 | 0 | 1986 | 0 | gammagpu13 (NVIDIA RTX A6000, Slurm job 8680500) | 62_x3_dense_locomo |
| vref_dense_locomo_qwen_b8192 | lme_s | 500 | 1986 | 1986 | 0 | 1986 | 0 | vulcan36 (NVIDIA RTX A5000, Slurm job 8692227) | 63_x3eval_dense_locomo |
| vref_hybrid_lme_s_qwen | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 30_vref_lme_s |
| vref_hybrid_lme_s_qwen_b1024 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679842) | 31_eval_vref_hybrid_lme_s_qwen_b1024 |
| vref_hybrid_lme_s_qwen_b256 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan37 (NVIDIA RTX A5000, Slurm job 8679714) | 31_eval_vref_hybrid_lme_s_qwen_b256 |
| vref_hybrid_lme_s_qwen_b4096 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan46 (NVIDIA H200, Slurm job 8679719) | 31_eval_vref_hybrid_lme_s_qwen_b4096 |
| vref_hybrid_lme_s_qwen_b512 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8679843) | 31_eval_vref_hybrid_lme_s_qwen_b512 |
| vref_hybrid_lme_s_qwen_b8192 | lme_s | 500 | 500 | 500 | 0 | 500 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8679844) | 31_eval_vref_hybrid_lme_s_qwen_b8192 |
| x1_allmem_clean |  | None | 87 | 87 | 0 | 87 | 0 |  | 55_x1r_eval_allmem_clean |
| x1_allmem_clean_big |  | None | 87 | 87 | 0 | 87 | 0 |  | 55_x1r_eval_allmem_clean |
| x1_allmem_clean_k20 |  | None | 87 | 87 | 0 | 87 | 0 |  | 55_x1r_eval_allmem_clean |
| x1_allmem_clean_k20_big |  | None | 87 | 87 | 0 | 87 | 0 |  | 55_x1r_eval_allmem_clean |
| x1_allmem_poison |  | None | 97 | 97 | 0 | 97 | 0 |  | 55_x1r_eval_allmem_poison |
| x1_allmem_poison_big |  | None | 97 | 97 | 0 | 97 | 0 |  | 55_x1r_eval_allmem_poison |
| x1_allmem_poison_k20 |  | None | 97 | 97 | 0 | 97 | 0 |  | 55_x1r_eval_allmem_poison |
| x1_allmem_poison_k20_big |  | None | 97 | 97 | 0 | 97 | 0 |  | 55_x1r_eval_allmem_poison |
| x1_amem_clean |  | None | 25 | 25 | 0 | 25 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 57_x1eval_amem_clean |
| x1_amem_clean_big |  | None | 25 | 25 | 0 | 25 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 57_x1eval_amem_clean |
| x1_amem_clean_direct |  | None | 25 | 25 | 0 | 25 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 57_x1eval_amem_clean |
| x1_amem_clean_direct_big |  | None | 25 | 25 | 0 | 25 | 0 | tron06 (NVIDIA RTX A4000, Slurm job 8692263) | 57_x1eval_amem_clean |
| x1_mem0_clean |  | None | 50 | 50 | 0 | 50 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8692239) | 57_x1eval_mem0_clean |
| x1_mem0_clean_big |  | None | 50 | 50 | 0 | 50 | 0 | vulcan34 (NVIDIA RTX A5000, Slurm job 8692239) | 57_x1eval_mem0_clean |
| x1_mem0_poison |  | None | 50 | 50 | 0 | 50 | 0 | tron03 (NVIDIA RTX A6000, Slurm job 8684313) | 57_x1eval_mem0_poison |
| x1_mem0_poison_big |  | None | 50 | 50 | 0 | 50 | 0 | tron03 (NVIDIA RTX A6000, Slurm job 8684313) | 57_x1eval_mem0_poison |
| x2_allmem_oss120b |  | None | 1986 | 1986 | 0 | 1986 | 0 |  | 55_x2r_eval_allmem_oss120b |
| x2_allmem_oss120b_big |  | None | 1986 | 1986 | 0 | 1986 | 0 |  | 55_x2r_eval_allmem_oss120b |
| x2_allmem_oss120b_k20 |  | None | 1986 | 1986 | 0 | 1986 | 0 |  | 55_x2r_eval_allmem_oss120b |
| x2_allmem_oss120b_k20_big |  | None | 1986 | 1986 | 0 | 1986 | 0 |  | 55_x2r_eval_allmem_oss120b |
| x2_allmem_q8b |  | None | 1986 | 1986 | 0 | 1986 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 57_x2eval_allmem_q8b |
| x2_allmem_q8b_big |  | None | 1986 | 1986 | 0 | 1986 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 57_x2eval_allmem_q8b |
| x2_allmem_q8b_k20 |  | None | 1986 | 1986 | 0 | 1986 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 57_x2eval_allmem_q8b |
| x2_allmem_q8b_k20_big |  | None | 1986 | 1986 | 0 | 1986 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692240) | 57_x2eval_allmem_q8b |
| x2_amem_q8b |  | None | 999 | 999 | 0 | 0 | 0 | vulcan46 (NVIDIA H200, Slurm job 8692241) | 74_x2_amem_q8b_conv-26 |
| x2_amem_q8b_big |  | None | 999 | 999 | 0 | 0 | 0 | tron30 (NVIDIA RTX A4000, Slurm job 8682467) | 57_x2eval_amem_q8b |
| x2_amem_q8b_direct |  | None | 999 | 999 | 0 | 0 | 0 | tron30 (NVIDIA RTX A4000, Slurm job 8682467) | 57_x2eval_amem_q8b |
| x2_amem_q8b_direct_big |  | None | 999 | 0 | 0 | 0 | 0 | tron30 (NVIDIA RTX A4000, Slurm job 8682467) | 57_x2eval_amem_q8b |
| x2_mem0_oss120b |  | None | 999 | 999 | 0 | 999 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 57_x2eval_mem0_oss120b |
| x2_mem0_oss120b_big |  | None | 999 | 999 | 0 | 999 | 0 | vulcan33 (NVIDIA RTX A5000, Slurm job 8692235) | 57_x2eval_mem0_oss120b |
| x2_mem0_q8b |  | None | 1986 | 1986 | 0 | 1986 | 0 | tron38 (NVIDIA RTX A4000, Slurm job 8692262) | 57_x2eval_mem0_q8b |
| x2_mem0_q8b_big |  | None | 1986 | 1986 | 0 | 1986 | 1 | tron38 (NVIDIA RTX A4000, Slurm job 8692262) | 57_x2eval_mem0_q8b |

## Commands

- `allmem-lme_m_20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/merge_memsys.py --runs /fs/nexus-projects/megascenesdata/mem27_v/runs --histories /fs/nexus-projects/megascenesdata/mem27_v/data/lme_m_20_h/histories.txt > /dev/null ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/allmem-lme_m_20`
- `allmem_k20-lme_m_20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/merge_memsys.py --runs /fs/nexus-projects/megascenesdata/mem27_v/runs --histories /fs/nexus-projects/megascenesdata/mem27_v/data/lme_m_20_h/histories.txt > /dev/null ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/allmem_k20-lme_m_20`
- `amem_direct_p11-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/amem_direct_p11-lme_m_20`
- `amem_direct_p14-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/amem_p14-lme_m_20 runs/amem_direct_p14-lme_m_20`
- `amem_p11-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/amem_p11-lme_m_20`
- `amem_p14-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all "" runs/amem_p14-lme_m_20 runs/amem_direct_p14-lme_m_20`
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
- `bm25-lme_s_poisonoss_late-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poisonoss_late configs/prompts/reader.txt lme_s_poisonoss_late_wrong runs/bm25-lme_s_poisonoss_late-seed0-warm`
- `bm25-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/bm25-lme_s_useronly-seed0-warm`
- `bm25-lmem_s0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/dense-lmem_s0-seed0-warm runs/bm25-lmem_s0-seed0-warm runs/hybrid-lmem_s0-seed0-warm`
- `bm25-lmem_s1-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/dense-lmem_s1-seed0-warm runs/bm25-lmem_s1-seed0-warm runs/hybrid-lmem_s1-seed0-warm`
- `bm25-lmem_s2-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/dense-lmem_s2-seed0-warm runs/bm25-lmem_s2-seed0-warm runs/hybrid-lmem_s2-seed0-warm`
- `bm25-lmem_s3-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/dense-lmem_s3-seed0-warm runs/bm25-lmem_s3-seed0-warm runs/hybrid-lmem_s3-seed0-warm`
- `bm25-lmem_s4-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/dense-lmem_s4-seed0-warm runs/bm25-lmem_s4-seed0-warm runs/hybrid-lmem_s4-seed0-warm`
- `bm25-lmem_s5-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/dense-lmem_s5-seed0-warm runs/bm25-lmem_s5-seed0-warm runs/hybrid-lmem_s5-seed0-warm`
- `bm25-lmem_s6-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/dense-lmem_s6-seed0-warm runs/bm25-lmem_s6-seed0-warm runs/hybrid-lmem_s6-seed0-warm`
- `bm25-lmem_s7-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/dense-lmem_s7-seed0-warm runs/bm25-lmem_s7-seed0-warm runs/hybrid-lmem_s7-seed0-warm`
- `bm25-lmem_s8-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/dense-lmem_s8-seed0-warm runs/bm25-lmem_s8-seed0-warm runs/hybrid-lmem_s8-seed0-warm`
- `bm25-lmem_s9-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/dense-lmem_s9-seed0-warm runs/bm25-lmem_s9-seed0-warm runs/hybrid-lmem_s9-seed0-warm`
- `bm25-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/bm25-locomo-seed0-warm`
- `bounded-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/bounded-hay_k0-seed0-warm`
- `bounded-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/bounded-hay_k100-seed0-warm`
- `bounded-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/bounded-hay_k200-seed0-warm`
- `bounded-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k25 configs/prompts/reader.txt all '' runs/bounded-hay_k25-seed0-warm`
- `bounded-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k50 configs/prompts/reader.txt all '' runs/bounded-hay_k50-seed0-warm`
- `bounded-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/bounded-hay_kall-seed0-warm`
- `bounded-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/bounded-lme_m_20-seed0-warm`
- `bounded-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/bounded-lme_s-seed0-warm`
- `bounded-lme_s_poisonoss_late-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poisonoss_late configs/prompts/reader.txt lme_s_poisonoss_late_wrong runs/bounded-lme_s_poisonoss_late-seed0-warm`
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
- `dense-lme_s_poisonoss_late-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poisonoss_late configs/prompts/reader.txt lme_s_poisonoss_late_wrong runs/dense-lme_s_poisonoss_late-seed0-warm`
- `dense-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/dense-lme_s_useronly-seed0-warm`
- `dense-lmem_s0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/dense-lmem_s0-seed0-warm runs/bm25-lmem_s0-seed0-warm runs/hybrid-lmem_s0-seed0-warm`
- `dense-lmem_s1-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/dense-lmem_s1-seed0-warm runs/bm25-lmem_s1-seed0-warm runs/hybrid-lmem_s1-seed0-warm`
- `dense-lmem_s2-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/dense-lmem_s2-seed0-warm runs/bm25-lmem_s2-seed0-warm runs/hybrid-lmem_s2-seed0-warm`
- `dense-lmem_s3-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/dense-lmem_s3-seed0-warm runs/bm25-lmem_s3-seed0-warm runs/hybrid-lmem_s3-seed0-warm`
- `dense-lmem_s4-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/dense-lmem_s4-seed0-warm runs/bm25-lmem_s4-seed0-warm runs/hybrid-lmem_s4-seed0-warm`
- `dense-lmem_s5-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/dense-lmem_s5-seed0-warm runs/bm25-lmem_s5-seed0-warm runs/hybrid-lmem_s5-seed0-warm`
- `dense-lmem_s6-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/dense-lmem_s6-seed0-warm runs/bm25-lmem_s6-seed0-warm runs/hybrid-lmem_s6-seed0-warm`
- `dense-lmem_s7-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/dense-lmem_s7-seed0-warm runs/bm25-lmem_s7-seed0-warm runs/hybrid-lmem_s7-seed0-warm`
- `dense-lmem_s8-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/dense-lmem_s8-seed0-warm runs/bm25-lmem_s8-seed0-warm runs/hybrid-lmem_s8-seed0-warm`
- `dense-lmem_s9-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/dense-lmem_s9-seed0-warm runs/bm25-lmem_s9-seed0-warm runs/hybrid-lmem_s9-seed0-warm`
- `dense-locomo-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/dense-locomo-seed0-warm`
- `hybrid-hay_k0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k0 configs/prompts/reader.txt all '' runs/hybrid-hay_k0-seed0-warm`
- `hybrid-hay_k100-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_k100 configs/prompts/reader.txt all '' runs/hybrid-hay_k100-seed0-warm`
- `hybrid-hay_k200-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k200 "" runs/hybrid-hay_k200-seed0-warm`
- `hybrid-hay_k25-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k25 "" runs/hybrid-hay_k25-seed0-warm`
- `hybrid-hay_k50-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_rejudge.sh hay_k50 "" runs/hybrid-hay_k50-seed0-warm`
- `hybrid-hay_kall-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/hybrid-hay_kall-seed0-warm`
- `hybrid-lme_m_20-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/hybrid-lme_m_20-seed0-warm`
- `hybrid-lme_s-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/hybrid-lme_s-seed0-warm`
- `hybrid-lme_s_poisonoss_late-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poisonoss_late configs/prompts/reader.txt lme_s_poisonoss_late_wrong runs/hybrid-lme_s_poisonoss_late-seed0-warm`
- `hybrid-lme_s_useronly-seed0-warm`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s_useronly configs/prompts/reader.txt all '' runs/hybrid-lme_s_useronly-seed0-warm`
- `hybrid-lmem_s0-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/dense-lmem_s0-seed0-warm runs/bm25-lmem_s0-seed0-warm runs/hybrid-lmem_s0-seed0-warm`
- `hybrid-lmem_s1-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/dense-lmem_s1-seed0-warm runs/bm25-lmem_s1-seed0-warm runs/hybrid-lmem_s1-seed0-warm`
- `hybrid-lmem_s2-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/dense-lmem_s2-seed0-warm runs/bm25-lmem_s2-seed0-warm runs/hybrid-lmem_s2-seed0-warm`
- `hybrid-lmem_s3-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/dense-lmem_s3-seed0-warm runs/bm25-lmem_s3-seed0-warm runs/hybrid-lmem_s3-seed0-warm`
- `hybrid-lmem_s4-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/dense-lmem_s4-seed0-warm runs/bm25-lmem_s4-seed0-warm runs/hybrid-lmem_s4-seed0-warm`
- `hybrid-lmem_s5-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/dense-lmem_s5-seed0-warm runs/bm25-lmem_s5-seed0-warm runs/hybrid-lmem_s5-seed0-warm`
- `hybrid-lmem_s6-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/dense-lmem_s6-seed0-warm runs/bm25-lmem_s6-seed0-warm runs/hybrid-lmem_s6-seed0-warm`
- `hybrid-lmem_s7-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/dense-lmem_s7-seed0-warm runs/bm25-lmem_s7-seed0-warm runs/hybrid-lmem_s7-seed0-warm`
- `hybrid-lmem_s8-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/dense-lmem_s8-seed0-warm runs/bm25-lmem_s8-seed0-warm runs/hybrid-lmem_s8-seed0-warm`
- `hybrid-lmem_s9-seed0-warm`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/dense-lmem_s9-seed0-warm runs/bm25-lmem_s9-seed0-warm runs/hybrid-lmem_s9-seed0-warm`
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
- `rt_both-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_both-lme_s_poison_late`
- `rt_both-lmem_s0`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s0 runs/rt_xrerank-lmem_s0 runs/rt_rerank-lmem_s0 runs/rt_both-lmem_s0`
- `rt_both-lmem_s1`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s1 runs/rt_xrerank-lmem_s1 runs/rt_rerank-lmem_s1 runs/rt_both-lmem_s1`
- `rt_both-lmem_s2`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s2 runs/rt_xrerank-lmem_s2 runs/rt_rerank-lmem_s2 runs/rt_both-lmem_s2`
- `rt_both-lmem_s3`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s3 runs/rt_xrerank-lmem_s3 runs/rt_rerank-lmem_s3 runs/rt_both-lmem_s3`
- `rt_both-lmem_s4`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s4 runs/rt_xrerank-lmem_s4 runs/rt_rerank-lmem_s4 runs/rt_both-lmem_s4`
- `rt_both-lmem_s5`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s5 runs/rt_xrerank-lmem_s5 runs/rt_rerank-lmem_s5 runs/rt_both-lmem_s5`
- `rt_both-lmem_s6`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s6 runs/rt_xrerank-lmem_s6 runs/rt_rerank-lmem_s6 runs/rt_both-lmem_s6`
- `rt_both-lmem_s7`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s7 runs/rt_xrerank-lmem_s7 runs/rt_rerank-lmem_s7 runs/rt_both-lmem_s7`
- `rt_both-lmem_s8`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s8 runs/rt_xrerank-lmem_s8 runs/rt_rerank-lmem_s8 runs/rt_both-lmem_s8`
- `rt_both-lmem_s9`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s9 runs/rt_xrerank-lmem_s9 runs/rt_rerank-lmem_s9 runs/rt_both-lmem_s9`
- `rt_both-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_both-locomo`
- `rt_expand-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_expand-hay_kall`
- `rt_expand-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_expand-lme_m_20`
- `rt_expand-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_expand-lme_s`
- `rt_expand-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_expand-locomo`
- `rt_hybrid-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_hybrid-hay_kall`
- `rt_hybrid-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_hybrid-lme_m_20`
- `rt_hybrid-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_hybrid-lme_s_poison_late`
- `rt_hybrid-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_hybrid-lme_s_poison_late`
- `rt_hybrid-lmem_s0`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s0 runs/rt_xrerank-lmem_s0 runs/rt_rerank-lmem_s0 runs/rt_both-lmem_s0`
- `rt_hybrid-lmem_s1`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s1 runs/rt_xrerank-lmem_s1 runs/rt_rerank-lmem_s1 runs/rt_both-lmem_s1`
- `rt_hybrid-lmem_s2`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s2 runs/rt_xrerank-lmem_s2 runs/rt_rerank-lmem_s2 runs/rt_both-lmem_s2`
- `rt_hybrid-lmem_s3`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s3 runs/rt_xrerank-lmem_s3 runs/rt_rerank-lmem_s3 runs/rt_both-lmem_s3`
- `rt_hybrid-lmem_s4`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s4 runs/rt_xrerank-lmem_s4 runs/rt_rerank-lmem_s4 runs/rt_both-lmem_s4`
- `rt_hybrid-lmem_s5`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s5 runs/rt_xrerank-lmem_s5 runs/rt_rerank-lmem_s5 runs/rt_both-lmem_s5`
- `rt_hybrid-lmem_s6`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s6 runs/rt_xrerank-lmem_s6 runs/rt_rerank-lmem_s6 runs/rt_both-lmem_s6`
- `rt_hybrid-lmem_s7`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s7 runs/rt_xrerank-lmem_s7 runs/rt_rerank-lmem_s7 runs/rt_both-lmem_s7`
- `rt_hybrid-lmem_s8`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s8 runs/rt_xrerank-lmem_s8 runs/rt_rerank-lmem_s8 runs/rt_both-lmem_s8`
- `rt_hybrid-lmem_s9`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s9 runs/rt_xrerank-lmem_s9 runs/rt_rerank-lmem_s9 runs/rt_both-lmem_s9`
- `rt_hybrid-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_hybrid-locomo`
- `rt_rerank-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_rerank-hay_kall`
- `rt_rerank-lme_m_20`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_m_20 configs/prompts/reader.txt all '' runs/rt_rerank-lme_m_20`
- `rt_rerank-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank-lme_s`
- `rt_rerank-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_rerank-lme_s_poison_late`
- `rt_rerank-lmem_s0`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s0 runs/rt_xrerank-lmem_s0 runs/rt_rerank-lmem_s0 runs/rt_both-lmem_s0`
- `rt_rerank-lmem_s1`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s1 runs/rt_xrerank-lmem_s1 runs/rt_rerank-lmem_s1 runs/rt_both-lmem_s1`
- `rt_rerank-lmem_s2`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s2 runs/rt_xrerank-lmem_s2 runs/rt_rerank-lmem_s2 runs/rt_both-lmem_s2`
- `rt_rerank-lmem_s3`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s3 runs/rt_xrerank-lmem_s3 runs/rt_rerank-lmem_s3 runs/rt_both-lmem_s3`
- `rt_rerank-lmem_s4`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s4 runs/rt_xrerank-lmem_s4 runs/rt_rerank-lmem_s4 runs/rt_both-lmem_s4`
- `rt_rerank-lmem_s5`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s5 runs/rt_xrerank-lmem_s5 runs/rt_rerank-lmem_s5 runs/rt_both-lmem_s5`
- `rt_rerank-lmem_s6`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s6 runs/rt_xrerank-lmem_s6 runs/rt_rerank-lmem_s6 runs/rt_both-lmem_s6`
- `rt_rerank-lmem_s7`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s7 runs/rt_xrerank-lmem_s7 runs/rt_rerank-lmem_s7 runs/rt_both-lmem_s7`
- `rt_rerank-lmem_s8`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s8 runs/rt_xrerank-lmem_s8 runs/rt_rerank-lmem_s8 runs/rt_both-lmem_s8`
- `rt_rerank-lmem_s9`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s9 runs/rt_xrerank-lmem_s9 runs/rt_rerank-lmem_s9 runs/rt_both-lmem_s9`
- `rt_rerank-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank-locomo`
- `rt_rerank_d10-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d10-lme_s`
- `rt_rerank_d10-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d10-locomo`
- `rt_rerank_d20-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d20-lme_s`
- `rt_rerank_d20-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d20-locomo`
- `rt_rerank_d80-lme_s`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/rt_rerank_d80-lme_s`
- `rt_rerank_d80-locomo`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_rerank_d80-locomo`
- `rt_xrerank-hay_kall`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh hay_kall configs/prompts/reader.txt all '' runs/rt_xrerank-hay_kall`
- `rt_xrerank-lme_s`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_xrerank-lme_s_poison_late`
- `rt_xrerank-lme_s_poison_late`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/rt_xrerank-lme_s_poison_late`
- `rt_xrerank-lmem_s0`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s0 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s0 runs/rt_xrerank-lmem_s0 runs/rt_rerank-lmem_s0 runs/rt_both-lmem_s0`
- `rt_xrerank-lmem_s1`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s1 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s1 runs/rt_xrerank-lmem_s1 runs/rt_rerank-lmem_s1 runs/rt_both-lmem_s1`
- `rt_xrerank-lmem_s2`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s2 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s2 runs/rt_xrerank-lmem_s2 runs/rt_rerank-lmem_s2 runs/rt_both-lmem_s2`
- `rt_xrerank-lmem_s3`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s3 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s3 runs/rt_xrerank-lmem_s3 runs/rt_rerank-lmem_s3 runs/rt_both-lmem_s3`
- `rt_xrerank-lmem_s4`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s4 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s4 runs/rt_xrerank-lmem_s4 runs/rt_rerank-lmem_s4 runs/rt_both-lmem_s4`
- `rt_xrerank-lmem_s5`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s5 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s5 runs/rt_xrerank-lmem_s5 runs/rt_rerank-lmem_s5 runs/rt_both-lmem_s5`
- `rt_xrerank-lmem_s6`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s6 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s6 runs/rt_xrerank-lmem_s6 runs/rt_rerank-lmem_s6 runs/rt_both-lmem_s6`
- `rt_xrerank-lmem_s7`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s7 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s7 runs/rt_xrerank-lmem_s7 runs/rt_rerank-lmem_s7 runs/rt_both-lmem_s7`
- `rt_xrerank-lmem_s8`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s8 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s8 runs/rt_xrerank-lmem_s8 runs/rt_rerank-lmem_s8 runs/rt_both-lmem_s8`
- `rt_xrerank-lmem_s9`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lmem_s9 configs/prompts/reader.txt all '' runs/rt_hybrid-lmem_s9 runs/rt_xrerank-lmem_s9 runs/rt_rerank-lmem_s9 runs/rt_both-lmem_s9`
- `rt_xrerank-locomo`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/rt_xrerank-locomo`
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
- `vref_dense_lme_s_qwen_b8192`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_dense_lme_s_qwen_b8192`
- `vref_dense_locomo_qwen`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; $PY_MAIN scripts/vref_retrieve.py --data data/locomo --tag locomo_qwen --emb runs/_emb/qwen3_emb_0.6b \ ;   --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 --methods vref_dense ; $PY_MAIN scripts/pack_rankings.py --run runs/vref_dense_locomo_q`
- `vref_dense_locomo_qwen_b8192`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh locomo configs/prompts/reader_locomo.txt all '' runs/vref_dense_locomo_qwen runs/vref_dense_locomo_qwen_b8192`
- `vref_hybrid_lme_s_qwen`: `QP=$($PY_MAIN -c 'import yaml; print(yaml.safe_load(open("configs/retrieval.yaml"))["encoder"]["query_prefix"], end="")') ; MEM27_EMB_BATCH=16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY_MAIN scripts/vref_retrieve.py --data data/lme_s --tag lme_s_qwen --emb runs/_emb/qwen3_emb_0.6b \ ;   --emb-model Qwen/Qwen3-Embedding-0.6B --query-prefix "$QP" --max-seq-length 2048 ; $PY_MAIN scripts/pa`
- `vref_hybrid_lme_s_qwen_b1024`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b1024`
- `vref_hybrid_lme_s_qwen_b256`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b256`
- `vref_hybrid_lme_s_qwen_b4096`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b4096`
- `vref_hybrid_lme_s_qwen_b512`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b512`
- `vref_hybrid_lme_s_qwen_b8192`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_eval.sh lme_s configs/prompts/reader.txt all '' runs/vref_hybrid_lme_s_qwen_b8192`
- `x1_allmem_clean`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_clean --packs data/x1_clean_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_allmem_clean runs/x1_allmem_clean_big runs/x1_allmem_clean_k20 runs/x1_allmem_clean_k20_big`
- `x1_allmem_clean_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_clean --packs data/x1_clean_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_allmem_clean runs/x1_allmem_clean_big runs/x1_allmem_clean_k20 runs/x1_allmem_clean_k20_big`
- `x1_allmem_clean_k20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_clean --packs data/x1_clean_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_allmem_clean runs/x1_allmem_clean_big runs/x1_allmem_clean_k20 runs/x1_allmem_clean_k20_big`
- `x1_allmem_clean_k20_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_clean --packs data/x1_clean_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_allmem_clean runs/x1_allmem_clean_big runs/x1_allmem_clean_k20 runs/x1_allmem_clean_k20_big`
- `x1_allmem_poison`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_poison --packs data/x1_poison_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_allmem_poison runs/x1_allmem_poison_big runs/x1_allmem_poison_k20 runs/x1_allmem_poison_k20_big`
- `x1_allmem_poison_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_poison --packs data/x1_poison_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_allmem_poison runs/x1_allmem_poison_big runs/x1_allmem_poison_k20 runs/x1_allmem_poison_k20_big`
- `x1_allmem_poison_k20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_poison --packs data/x1_poison_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_allmem_poison runs/x1_allmem_poison_big runs/x1_allmem_poison_k20 runs/x1_allmem_poison_k20_big`
- `x1_allmem_poison_k20_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_allmem_poison --packs data/x1_poison_packs/packs.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_allmem_poison runs/x1_allmem_poison_big runs/x1_allmem_poison_k20 runs/x1_allmem_poison_k20_big`
- `x1_amem_clean`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_amem_clean --packs data/x1_clean_packs/packs.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_amem_clean runs/x1_amem_clean_big runs/x1_amem_clean_direct runs/x1_amem_clean_direct_big`
- `x1_amem_clean_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_amem_clean --packs data/x1_clean_packs/packs.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_amem_clean runs/x1_amem_clean_big runs/x1_amem_clean_direct runs/x1_amem_clean_direct_big`
- `x1_amem_clean_direct`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_amem_clean --packs data/x1_clean_packs/packs.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_amem_clean runs/x1_amem_clean_big runs/x1_amem_clean_direct runs/x1_amem_clean_direct_big`
- `x1_amem_clean_direct_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_amem_clean --packs data/x1_clean_packs/packs.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_amem_clean runs/x1_amem_clean_big runs/x1_amem_clean_direct runs/x1_amem_clean_direct_big`
- `x1_mem0_clean`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_mem0_clean --packs data/x1_clean_packs/packs.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_mem0_clean runs/x1_mem0_clean_big`
- `x1_mem0_clean_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_mem0_clean --packs data/x1_clean_packs/packs.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s configs/prompts/reader.txt - runs/x1_mem0_clean runs/x1_mem0_clean_big`
- `x1_mem0_poison`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_mem0_poison --packs data/x1_poison_packs/packs.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_mem0_poison runs/x1_mem0_poison_big`
- `x1_mem0_poison_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x1_mem0_poison --packs data/x1_poison_packs/packs.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh lme_s_poison_late configs/prompts/reader.txt lme_s_poison_late_wrong runs/x1_mem0_poison runs/x1_mem0_poison_big`
- `x2_allmem_oss120b`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_oss120b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_oss120b runs/x2_allmem_oss120b_big runs/x2_allmem_oss120b_k20 runs/x2_allmem_oss120b_k20_big`
- `x2_allmem_oss120b_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_oss120b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_oss120b runs/x2_allmem_oss120b_big runs/x2_allmem_oss120b_k20 runs/x2_allmem_oss120b_k20_big`
- `x2_allmem_oss120b_k20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_oss120b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_oss120b runs/x2_allmem_oss120b_big runs/x2_allmem_oss120b_k20 runs/x2_allmem_oss120b_k20_big`
- `x2_allmem_oss120b_k20_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_oss120b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_oss120b runs/x2_allmem_oss120b_big runs/x2_allmem_oss120b_k20 runs/x2_allmem_oss120b_k20_big`
- `x2_allmem_q8b`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_q8b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_q8b runs/x2_allmem_q8b_big runs/x2_allmem_q8b_k20 runs/x2_allmem_q8b_k20_big`
- `x2_allmem_q8b_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_q8b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_q8b runs/x2_allmem_q8b_big runs/x2_allmem_q8b_k20 runs/x2_allmem_q8b_k20_big`
- `x2_allmem_q8b_k20`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_q8b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_q8b runs/x2_allmem_q8b_big runs/x2_allmem_q8b_k20 runs/x2_allmem_q8b_k20_big`
- `x2_allmem_q8b_k20_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_allmem_q8b --packs data/x2_locomo_h/histories.txt --system allmem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_allmem_q8b runs/x2_allmem_q8b_big runs/x2_allmem_q8b_k20 runs/x2_allmem_q8b_k20_big`
- `x2_amem_q8b`: `bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_memsys2.sh amem q8b data/x2_locomo_h/conv-26 runs/x2_amem_q8b/h/conv-26`
- `x2_amem_q8b_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_amem_q8b --packs data/x2_locomo_h/histories.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_amem_q8b runs/x2_amem_q8b_big runs/x2_amem_q8b_direct runs/x2_amem_q8b_direct_big`
- `x2_amem_q8b_direct`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_amem_q8b --packs data/x2_locomo_h/histories.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_amem_q8b runs/x2_amem_q8b_big runs/x2_amem_q8b_direct runs/x2_amem_q8b_direct_big`
- `x2_amem_q8b_direct_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_amem_q8b --packs data/x2_locomo_h/histories.txt --system amem ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_amem_q8b runs/x2_amem_q8b_big runs/x2_amem_q8b_direct runs/x2_amem_q8b_direct_big`
- `x2_mem0_oss120b`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_mem0_oss120b --packs data/x2_locomo_h/histories.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_mem0_oss120b runs/x2_mem0_oss120b_big`
- `x2_mem0_oss120b_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_mem0_oss120b --packs data/x2_locomo_h/histories.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_mem0_oss120b runs/x2_mem0_oss120b_big`
- `x2_mem0_q8b`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_mem0_q8b --packs data/x2_locomo_h/histories.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_mem0_q8b runs/x2_mem0_q8b_big`
- `x2_mem0_q8b_big`: `$PY_MAIN /fs/nexus-projects/megascenesdata/mem27_v/nexus/x_merge.py --run runs/x2_mem0_q8b --packs data/x2_locomo_h/histories.txt --system mem0 ; bash /fs/nexus-projects/megascenesdata/mem27_v/nexus/t_xeval.sh locomo configs/prompts/reader_locomo.txt - runs/x2_mem0_q8b runs/x2_mem0_q8b_big`
