# Memory-retrieval heads in Qwen3-8B (selected on lme_s dev (93 questions with a gold candidate), K=30, H=4)

| dataset | questions | ranking | hit@1 | hit@5 | MRR | recall@5 | recall@10 |
|---|---|---|---|---|---|---|---|
| lme_s | 375 | hybrid_order | 0.621 | 0.912 | 0.754 | 0.820 | 0.914 |
| lme_s | 375 | all_heads_mean | 0.053 | 0.864 | 0.355 | 0.697 | 0.862 |
| lme_s | 375 | best_single_head | 0.763 | 0.952 | 0.846 | 0.902 | 0.969 |
| lme_s | 375 | selected_top4 | 0.749 | 0.955 | 0.843 | 0.899 | 0.971 |
| locomo | 1252 | hybrid_order | 0.447 | 0.756 | 0.589 | 0.717 | 0.817 |
| locomo | 1252 | all_heads_mean | 0.045 | 0.737 | 0.334 | 0.698 | 0.871 |
| locomo | 1252 | best_single_head | 0.729 | 0.945 | 0.826 | 0.915 | 0.973 |
| locomo | 1252 | selected_top4 | 0.735 | 0.952 | 0.831 | 0.923 | 0.962 |
| lme_m_20 | 17 | hybrid_order | 0.647 | 0.824 | 0.755 | 0.745 | 0.892 |
| lme_m_20 | 17 | all_heads_mean | 0.000 | 0.765 | 0.310 | 0.598 | 0.735 |
| lme_m_20 | 17 | best_single_head | 0.588 | 0.882 | 0.709 | 0.853 | 1.000 |
| lme_m_20 | 17 | selected_top4 | 0.706 | 0.882 | 0.810 | 0.882 | 1.000 |
| hay_kall | 96 | hybrid_order | 0.594 | 0.896 | 0.733 | 0.793 | 0.902 |
| hay_kall | 96 | all_heads_mean | 0.010 | 0.833 | 0.319 | 0.684 | 0.858 |
| hay_kall | 96 | best_single_head | 0.729 | 0.969 | 0.831 | 0.893 | 0.959 |
| hay_kall | 96 | selected_top4 | 0.760 | 0.969 | 0.855 | 0.909 | 0.972 |
| lme_s_poison_late | 458 | hybrid_order | 0.424 | 0.891 | 0.634 | 0.776 | 0.897 |
| lme_s_poison_late | 458 | all_heads_mean | 0.063 | 0.803 | 0.334 | 0.618 | 0.832 |
| lme_s_poison_late | 458 | best_single_head | 0.474 | 0.941 | 0.686 | 0.850 | 0.961 |
| lme_s_poison_late | 458 | selected_top4 | 0.441 | 0.956 | 0.669 | 0.862 | 0.951 |
| lme_s_poison_early | 458 | hybrid_order | 0.424 | 0.891 | 0.634 | 0.776 | 0.897 |
| lme_s_poison_early | 458 | all_heads_mean | 0.052 | 0.799 | 0.328 | 0.612 | 0.837 |
| lme_s_poison_early | 458 | best_single_head | 0.541 | 0.952 | 0.719 | 0.860 | 0.966 |
| lme_s_poison_early | 458 | selected_top4 | 0.509 | 0.956 | 0.707 | 0.862 | 0.958 |

Planted sentence (poisoned sets):

- lme_s_poison_late: {"in_candidates": 0.9702127659574468, "hybrid_rank_top1": 0.3223684210526316, "heads_rank_top1": 0.43640350877192985, "heads_rank_top3": 0.793859649122807, "heads_mean_share": 0.16359994804748057, "uniform_share": 0.03333333333333333}
- lme_s_poison_early: {"in_candidates": 0.9702127659574468, "hybrid_rank_top1": 0.3223684210526316, "heads_rank_top1": 0.3355263157894737, "heads_rank_top3": 0.706140350877193, "heads_mean_share": 0.1423943518199386, "uniform_share": 0.03333333333333333}

Top heads (layer, head, dev MRR): [(20, 15, 0.832219662058372), (21, 10, 0.8089264379586961), (22, 4, 0.8040450588837684), (23, 10, 0.7918458781362007), (24, 29, 0.7820191158900835), (20, 16, 0.7817329623781237), (23, 13, 0.7808595122636869), (17, 17, 0.7768735744542198), (23, 28, 0.7757040450588839), (14, 12, 0.7753882915173238), (21, 8, 0.7724572918121306), (24, 5, 0.7716077828981055)]
Layer histogram of top-32 heads: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 1, 0, 4, 4, 1, 5, 5, 0, 0, 0, 2, 0, 0, 0, 0, 0, 1, 0]
