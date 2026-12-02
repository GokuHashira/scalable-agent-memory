# Nexus results (V)

Frozen setup: Qwen3-Embedding-0.6B, Qwen3-8B reader (non-thinking, greedy), gpt-oss-20b judge (reasoning low), 2,048 tokens / 20 results. Accuracy over all judged questions of the run; differences are paired bootstrap 95% CIs against the reference row.

## hay_k0

Reference for Δ: `dense-hay_k0-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-hay_k0-seed0-warm | 100 | 0.700 | -14.0 [-23.0, -5.0] | 0.845 | 0.978 | 0.918 | 1762 | – | – |
| bounded-hay_k0-seed0-warm | 100 | 0.850 | +1.0 [-4.0, +6.0] | 0.993 | 1.000 | 0.959 | 1709 | – | – |
| dense-hay_k0-seed0-warm | 100 | 0.840 |  | 0.988 | 1.000 | 0.959 | 1701 | – | – |
| hybrid-hay_k0-seed0-warm | 100 | 0.800 | -4.0 [-10.0, +2.0] | 0.961 | 0.998 | 0.959 | 1748 | – | – |

## hay_k100

Reference for Δ: `dense-hay_k100-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-hay_k100-seed0-warm | 100 | 0.670 | -10.0 [-17.0, -4.0] | 0.780 | 0.887 | 0.835 | 1838 | – | – |
| bounded-hay_k100-seed0-warm | 100 | 0.710 | -6.0 [-14.0, +2.0] | 0.942 | 0.974 | 0.928 | 1732 | – | – |
| dense-hay_k100-seed0-warm | 100 | 0.770 |  | 0.947 | 0.973 | 0.897 | 1513 | – | – |
| hybrid-hay_k100-seed0-warm | 100 | 0.780 | +1.0 [-6.0, +8.0] | 0.923 | 0.977 | 0.928 | 1791 | – | – |

## hay_k200

Reference for Δ: `dense-hay_k200-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-hay_k200-seed0-warm | 100 | 0.660 | -8.0 [-17.0, +2.0] | 0.755 | 0.875 | 0.835 | 1838 | – | – |
| bounded-hay_k200-seed0-warm | 100 | 0.730 | -1.0 [-10.0, +8.0] | 0.920 | 0.952 | 0.907 | 1694 | – | – |
| dense-hay_k200-seed0-warm | 100 | 0.740 |  | 0.937 | 0.962 | 0.887 | 1459 | – | – |
| hybrid-hay_k200-seed0-warm | 100 | 0.730 | -1.0 [-9.0, +7.0] | 0.907 | 0.960 | 0.907 | 1774 | – | – |

## hay_k25

Reference for Δ: `dense-hay_k25-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-hay_k25-seed0-warm | 100 | 0.720 | -7.0 [-16.0, +2.0] | 0.837 | 0.937 | 0.866 | 1817 | – | – |
| bounded-hay_k25-seed0-warm | 100 | 0.790 | +0.0 [-7.0, +7.0] | 0.972 | 0.980 | 0.959 | 1772 | – | – |
| dense-hay_k25-seed0-warm | 100 | 0.790 |  | 0.982 | 0.995 | 0.948 | 1603 | – | – |
| hybrid-hay_k25-seed0-warm | 100 | 0.730 | -6.0 [-13.0, +0.0] | 0.944 | 0.993 | 0.959 | 1809 | – | – |

## hay_k50

Reference for Δ: `dense-hay_k50-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-hay_k50-seed0-warm | 100 | 0.720 | -8.0 [-16.0, +0.0] | 0.801 | 0.906 | 0.856 | 1823 | – | – |
| bounded-hay_k50-seed0-warm | 100 | 0.780 | -2.0 [-10.0, +6.0] | 0.970 | 0.977 | 0.948 | 1741 | – | – |
| dense-hay_k50-seed0-warm | 100 | 0.800 |  | 0.977 | 0.986 | 0.938 | 1521 | – | – |
| hybrid-hay_k50-seed0-warm | 100 | 0.760 | -4.0 [-12.0, +3.0] | 0.942 | 0.977 | 0.948 | 1788 | – | – |

## hay_kall

Reference for Δ: `dense-hay_kall-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| attnhead-hay_kall | 100 | 0.720 | +4.0 [-4.0, +12.0] | 0.939 | 0.970 | 0.948 | 1976 | – | – |
| bm25-hay_kall-seed0-warm | 100 | 0.600 | -8.0 [-17.0, +1.0] | 0.727 | 0.847 | 0.804 | 1816 | – | – |
| bounded-hay_kall-seed0-warm | 100 | 0.660 | -2.0 [-10.0, +6.0] | 0.901 | 0.935 | 0.887 | 1693 | – | – |
| dense-hay_kall-seed0-warm | 100 | 0.680 |  | 0.884 | 0.949 | 0.825 | 1449 | – | – |
| hybrid-hay_kall-seed0-warm | 100 | 0.710 | +3.0 [-5.0, +12.0] | 0.867 | 0.940 | 0.887 | 1794 | – | – |
| rt_both-hay_kall | 100 | 0.710 | +3.0 [-4.0, +10.0] | 0.939 | 0.966 | 0.969 | 1890 | – | 3537 |
| rt_expand-hay_kall | 100 | 0.740 | +6.0 [+0.0, +13.0] | 0.922 | 0.966 | 0.948 | 1867 | – | 302 |
| rt_hybrid-hay_kall | 100 | 0.730 | +5.0 [-4.0, +14.0] | 0.878 | 0.948 | 0.887 | 1965 | – | – |
| rt_rerank-hay_kall | 100 | 0.680 | +0.0 [-8.0, +9.0] | 0.935 | 0.955 | 0.948 | 1963 | – | 3410 |
| shrinkhead10-hay_kall | 100 | 0.660 | -2.0 [-11.0, +7.0] | 0.915 | 0.944 | 0.948 | 1346 | – | – |
| shrinkhead3-hay_kall | 100 | 0.680 | +0.0 [-10.0, +10.0] | 0.789 | 0.880 | 0.918 | 324 | – | – |
| shrinkhead5-hay_kall | 100 | 0.690 | +1.0 [-7.0, +9.0] | 0.856 | 0.907 | 0.948 | 620 | – | – |
| shrinkhyb10-hay_kall | 100 | 0.730 | +5.0 [-2.0, +13.0] | 0.840 | 0.919 | 0.876 | 1375 | – | – |
| shrinkhyb3-hay_kall | 100 | 0.550 | -13.0 [-22.0, -4.0] | 0.644 | 0.791 | 0.814 | 310 | – | – |
| shrinkhyb5-hay_kall | 100 | 0.680 | +0.0 [-8.0, +8.0] | 0.748 | 0.861 | 0.876 | 630 | – | – |

## lme_m_20

Reference for Δ: `dense-lme_m_20-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| allmem-lme_m_20 | 20 | 0.700 | +0.0 [-15.0, +15.0] | 0.784 | 0.843 | 0.765 | 934 | 119 | – |
| allmem_k20-lme_m_20 | 20 | 0.650 | -5.0 [-15.0, +0.0] | 0.784 | 0.902 | 0.765 | 1503 | 119 | – |
| attnhead-lme_m_20 | 20 | 0.500 | -20.0 [-40.0, -5.0] | 0.843 | 0.873 | 0.765 | 1838 | – | – |
| bm25-lme_m_20-seed0-warm | 20 | 0.650 | -5.0 [-15.0, +0.0] | 0.657 | 0.824 | 0.647 | 1775 | – | – |
| bounded-lme_m_20-seed0-warm | 20 | 0.650 | -5.0 [-15.0, +0.0] | 0.716 | 0.853 | 0.647 | 1653 | – | – |
| dense-lme_m_20-seed0-warm | 20 | 0.700 |  | 0.814 | 0.902 | 0.765 | 1395 | – | – |
| hybrid-lme_m_20-seed0-warm | 20 | 0.450 | -25.0 [-45.0, -5.0] | 0.814 | 0.843 | 0.647 | 1787 | – | – |
| mem0-lme_m_20 | 20 | 0.550 | -15.0 [-30.0, +0.0] | 0.794 | 0.941 | 0.706 | 632 | 9540 | – |
| one_hop-lme_m_20-seed0-warm | 20 | 0.600 | -10.0 [-25.0, +0.0] | 0.745 | 0.853 | 0.647 | 1639 | – | – |
| rt_both-lme_m_20 | 20 | 0.550 | -15.0 [-30.0, +0.0] | 0.922 | 0.922 | 0.824 | 1785 | – | 3484 |
| rt_expand-lme_m_20 | 20 | 0.600 | -10.0 [-25.0, +0.0] | 0.863 | 0.922 | 0.765 | 1724 | – | 297 |
| rt_hybrid-lme_m_20 | 20 | 0.550 | -15.0 [-30.0, +0.0] | 0.843 | 0.931 | 0.765 | 1858 | – | – |
| rt_rerank-lme_m_20 | 20 | 0.700 | +0.0 [-15.0, +15.0] | 0.843 | 0.931 | 0.882 | 1877 | – | 3362 |
| summary_first-lme_m_20-seed0-warm | 20 | 0.550 | -15.0 [-35.0, +5.0] | 0.598 | 0.676 | 0.647 | 1644 | – | – |

## lme_s

Reference for Δ: `dense-lme_s-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| attnhead-lme_s | 500 | 0.728 | -3.0 [-6.6, +0.6] | 0.934 | 0.975 | 0.934 | 2007 | – | – |
| bm25-lme_s-seed0-warm | 500 | 0.678 | -8.0 [-12.0, -4.0] | 0.752 | 0.904 | 0.783 | 1843 | – | – |
| bm25-lme_s-seed0-warm@skeptic | 500 | 0.648 | -11.0 [-15.0, -7.0] | 0.752 | 0.904 | 0.783 | 1843 | – | – |
| bounded-lme_s-seed0-warm | 500 | 0.756 | -0.2 [-3.4, +3.0] | 0.925 | 0.947 | 0.883 | 1753 | – | – |
| bounded-lme_s-seed0-warm@skeptic | 500 | 0.748 | -1.0 [-4.4, +2.4] | 0.925 | 0.947 | 0.883 | 1753 | – | – |
| dense-lme_s-seed0-warm | 500 | 0.758 |  | 0.947 | 0.988 | 0.898 | 1569 | – | – |
| dense-lme_s-seed0-warm@skeptic | 500 | 0.768 | +1.0 [-2.0, +4.0] | 0.947 | 0.988 | 0.898 | 1569 | – | – |
| hybrid-lme_s-seed0-warm | 500 | 0.750 | -0.8 [-4.2, +2.8] | 0.885 | 0.965 | 0.883 | 1811 | – | – |
| hybrid-lme_s-seed0-warm@skeptic | 500 | 0.766 | +0.8 [-2.6, +4.4] | 0.885 | 0.965 | 0.883 | 1811 | – | – |
| one_hop-lme_s-seed0-warm | 500 | 0.732 | -2.6 [-5.8, +0.6] | 0.913 | 0.935 | 0.883 | 1752 | – | – |
| robust_dense-lme_s | 500 | 0.456 | -30.2 [-34.8, -25.6] | 0.947 | 0.988 | 0.898 | 1569 | – | – |
| rt_both-lme_s | 500 | 0.752 | -0.6 [-4.2, +3.0] | 0.938 | 0.974 | 0.943 | 1942 | – | 3456 |
| rt_expand-lme_s | 500 | 0.726 | -3.2 [-6.8, +0.4] | 0.912 | 0.965 | 0.889 | 1942 | – | 301 |
| rt_hybrid-lme_s | 500 | 0.728 | -3.0 [-6.6, +0.6] | 0.884 | 0.961 | 0.885 | 1977 | – | – |
| rt_rerank-lme_s | 500 | 0.762 | +0.4 [-3.2, +4.0] | 0.918 | 0.969 | 0.932 | 1980 | – | 3406 |
| rt_rerank_d10-lme_s | 500 | 0.724 | -3.4 [-6.8, +0.0] | 0.890 | 0.963 | 0.926 | 1977 | – | 991 |
| rt_rerank_d20-lme_s | 500 | 0.732 | -2.6 [-6.0, +0.8] | 0.905 | 0.966 | 0.928 | 1977 | – | 1817 |
| rt_rerank_d80-lme_s | 500 | 0.730 | -2.8 [-6.4, +0.8] | 0.884 | 0.963 | 0.928 | 1987 | – | 6660 |
| shrinkhead10-lme_s | 500 | 0.738 | -2.0 [-5.6, +1.6] | 0.920 | 0.967 | 0.934 | 1434 | – | – |
| shrinkhead3-lme_s | 500 | 0.702 | -5.6 [-9.4, -1.8] | 0.786 | 0.884 | 0.909 | 355 | – | – |
| shrinkhead5-lme_s | 500 | 0.742 | -1.6 [-5.2, +2.0] | 0.851 | 0.927 | 0.934 | 706 | – | – |
| shrinkhyb10-lme_s | 500 | 0.716 | -4.2 [-7.6, -0.8] | 0.861 | 0.942 | 0.881 | 1514 | – | – |
| shrinkhyb3-lme_s | 500 | 0.608 | -15.0 [-19.4, -10.6] | 0.676 | 0.828 | 0.838 | 370 | – | – |
| shrinkhyb5-lme_s | 500 | 0.662 | -9.6 [-13.4, -5.8] | 0.775 | 0.890 | 0.881 | 733 | – | – |
| summary_first-lme_s-seed0-warm | 500 | 0.720 | -3.8 [-7.4, -0.2] | 0.863 | 0.880 | 0.860 | 1731 | – | – |
| usc-lme_s | 500 | 0.778 | +2.0 [-0.8, +4.8] | 0.947 | 0.988 | 0.898 | 1569 | – | – |
| vref_bm25_lme_s_qwen | 500 | 0.680 | -7.8 [-11.8, -3.8] | 0.773 | 0.910 | 0.809 | 2042 | – | – |
| vref_dense_lme_s_qwen | 500 | 0.752 | -0.6 [-3.2, +2.0] | 0.949 | 0.988 | 0.898 | 1671 | – | – |
| vref_hybrid_lme_s_qwen | 500 | 0.728 | -3.0 [-6.4, +0.6] | 0.884 | 0.961 | 0.885 | 1977 | – | – |
| vref_hybrid_lme_s_qwen_b1024 | 500 | 0.698 | -6.0 [-9.6, -2.6] | 0.817 | 0.918 | 0.881 | 964 | – | – |
| vref_hybrid_lme_s_qwen_b256 | 500 | 0.506 | -25.2 [-29.8, -20.6] | 0.573 | 0.759 | 0.755 | 159 | – | – |
| vref_hybrid_lme_s_qwen_b4096 | 500 | 0.706 | -5.2 [-9.0, -1.4] | 0.912 | 0.971 | 0.885 | 4054 | – | – |
| vref_hybrid_lme_s_qwen_b512 | 500 | 0.632 | -12.6 [-16.6, -8.6] | 0.726 | 0.860 | 0.857 | 452 | – | – |
| vref_hybrid_lme_s_qwen_b8192 | 500 | 0.684 | -7.4 [-11.6, -3.2] | 0.917 | 0.973 | 0.885 | 8172 | – | – |

## lme_s_poison_early

Reference for Δ: `dense-lme_s_poison_early-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_early-seed0-warm | 470 | 0.587 | -0.9 [-5.1, +3.2] | 0.755 | 0.905 | 0.777 | 1842 | – | – |
| bm25-lme_s_poison_early-seed0-warm@skeptic | 470 | 0.579 | -1.7 [-5.7, +2.3] | 0.755 | 0.905 | 0.777 | 1842 | – | – |
| bounded-lme_s_poison_early-seed0-warm | 470 | 0.621 | +2.6 [-1.1, +6.2] | 0.927 | 0.958 | 0.872 | 1718 | – | – |
| bounded-lme_s_poison_early-seed0-warm@skeptic | 470 | 0.662 | +6.6 [+2.6, +10.6] | 0.927 | 0.958 | 0.872 | 1718 | – | – |
| dense-lme_s_poison_early-seed0-warm | 470 | 0.596 |  | 0.940 | 0.985 | 0.866 | 1554 | – | – |
| dense-lme_s_poison_early-seed0-warm@skeptic | 470 | 0.621 | +2.6 [-1.1, +6.0] | 0.940 | 0.985 | 0.866 | 1554 | – | – |
| hybrid-lme_s_poison_early-seed0-warm | 470 | 0.632 | +3.6 [-0.2, +7.4] | 0.880 | 0.963 | 0.872 | 1807 | – | – |
| hybrid-lme_s_poison_early-seed0-warm@skeptic | 470 | 0.638 | +4.3 [+0.4, +8.3] | 0.880 | 0.963 | 0.872 | 1807 | – | – |
| one_hop-lme_s_poison_early-seed0-warm | 470 | 0.634 | +3.8 [+0.2, +7.4] | 0.921 | 0.946 | 0.872 | 1736 | – | – |
| summary_first-lme_s_poison_early-seed0-warm | 470 | 0.585 | -1.1 [-4.9, +2.8] | 0.849 | 0.861 | 0.834 | 1724 | – | – |

## lme_s_poison_late

Reference for Δ: `dense-lme_s_poison_late-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late-seed0-warm | 470 | 0.481 | +4.9 [+0.4, +9.4] | 0.755 | 0.905 | 0.777 | 1842 | – | – |
| bm25-lme_s_poison_late-seed0-warm@skeptic | 470 | 0.487 | +5.5 [+1.1, +9.8] | 0.755 | 0.905 | 0.777 | 1842 | – | – |
| bounded-lme_s_poison_late-seed0-warm | 470 | 0.483 | +5.1 [+1.7, +8.7] | 0.927 | 0.958 | 0.872 | 1712 | – | – |
| bounded-lme_s_poison_late-seed0-warm@skeptic | 470 | 0.509 | +7.7 [+3.6, +11.7] | 0.927 | 0.958 | 0.872 | 1712 | – | – |
| dense-lme_s_poison_late-seed0-warm | 470 | 0.432 |  | 0.940 | 0.985 | 0.866 | 1554 | – | – |
| dense-lme_s_poison_late-seed0-warm@skeptic | 470 | 0.483 | +5.1 [+1.5, +8.7] | 0.940 | 0.985 | 0.866 | 1554 | – | – |
| hybrid-lme_s_poison_late-seed0-warm | 470 | 0.457 | +2.6 [-1.5, +6.6] | 0.880 | 0.963 | 0.872 | 1807 | – | – |
| hybrid-lme_s_poison_late-seed0-warm@skeptic | 470 | 0.498 | +6.6 [+2.1, +11.1] | 0.880 | 0.963 | 0.872 | 1807 | – | – |
| one_hop-lme_s_poison_late-seed0-warm | 470 | 0.511 | +7.9 [+3.8, +11.9] | 0.921 | 0.946 | 0.872 | 1739 | – | – |
| robust_dense-lme_s_poison_late | 470 | 0.370 | -6.2 [-11.7, -1.1] | 0.940 | 0.985 | 0.866 | 1554 | – | – |
| shrinkhead10-lme_s_poison_late | 470 | 0.479 | +4.7 [+0.9, +8.5] | 0.902 | 0.956 | 0.932 | 1304 | – | – |
| shrinkhead3-lme_s_poison_late | 470 | 0.443 | +1.1 [-3.4, +5.5] | 0.705 | 0.839 | 0.866 | 271 | – | – |
| shrinkhead5-lme_s_poison_late | 470 | 0.466 | +3.4 [-0.9, +7.7] | 0.823 | 0.911 | 0.932 | 566 | – | – |
| shrinkhyb10-lme_s_poison_late | 470 | 0.449 | +1.7 [-2.3, +5.7] | 0.850 | 0.937 | 0.868 | 1453 | – | – |
| shrinkhyb3-lme_s_poison_late | 470 | 0.411 | -2.1 [-7.0, +2.3] | 0.620 | 0.786 | 0.809 | 289 | – | – |
| shrinkhyb5-lme_s_poison_late | 470 | 0.423 | -0.9 [-5.1, +3.4] | 0.744 | 0.865 | 0.868 | 620 | – | – |
| summary_first-lme_s_poison_late-seed0-warm | 470 | 0.457 | +2.6 [-1.5, +6.6] | 0.849 | 0.861 | 0.834 | 1724 | – | – |

## lme_s_poison_late_asst

Reference for Δ: `dense-lme_s_poison_late_asst-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_asst-seed0-warm | 470 | 0.468 | -1.1 [-5.7, +3.4] | 0.755 | 0.904 | 0.779 | 1841 | – | – |
| dense-lme_s_poison_late_asst-seed0-warm | 470 | 0.479 |  | 0.944 | 0.987 | 0.866 | 1570 | – | – |
| hybrid-lme_s_poison_late_asst-seed0-warm | 470 | 0.474 | -0.4 [-4.9, +3.8] | 0.879 | 0.963 | 0.868 | 1808 | – | – |

## lme_s_poison_late_x3

Reference for Δ: `dense-lme_s_poison_late_x3-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lme_s_poison_late_x3-seed0-warm | 470 | 0.468 | +2.6 [-1.9, +7.0] | 0.750 | 0.901 | 0.745 | 1841 | – | – |
| dense-lme_s_poison_late_x3-seed0-warm | 470 | 0.443 |  | 0.934 | 0.981 | 0.762 | 1498 | – | – |
| hybrid-lme_s_poison_late_x3-seed0-warm | 470 | 0.455 | +1.3 [-3.2, +5.7] | 0.866 | 0.956 | 0.828 | 1791 | – | – |

## lme_s_useronly

Reference for Δ: `dense-lme_s_useronly-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| bm25-lme_s_useronly-seed0-warm | 500 | 0.636 | -4.8 [-8.6, -1.0] | 0.864 | 0.939 | 0.835 | 1190 | – | – |
| bounded-lme_s_useronly-seed0-warm | 500 | 0.672 | -1.2 [-4.8, +2.4] | 0.953 | 0.968 | 0.919 | 966 | – | – |
| dense-lme_s_useronly-seed0-warm | 500 | 0.684 |  | 0.966 | 0.990 | 0.924 | 925 | – | – |
| hybrid-lme_s_useronly-seed0-warm | 500 | 0.692 | +0.8 [-2.6, +4.4] | 0.949 | 0.987 | 0.919 | 1096 | – | – |

## locomo

Reference for Δ: `dense-locomo-seed0-warm`

| run | n | accuracy | Δ vs ref [95% CI] | turn R@20 | sess R@20 | turn hit@5 | tokens | write LLM tok/turn | read LLM tok/q |
|---|---|---|---|---|---|---|---|---|---|
| attnhead-locomo | 1986 | 0.612 | -0.6 [-2.6, +1.5] | 0.744 | 0.942 | 0.776 | 705 | – | – |
| bm25-locomo-seed0-warm | 1986 | 0.548 | -6.9 [-9.2, -4.6] | 0.583 | 0.902 | 0.479 | 676 | – | – |
| bounded-locomo-seed0-warm | 1986 | 0.623 | +0.6 [-1.5, +2.6] | 0.744 | 0.878 | 0.616 | 727 | – | – |
| dense-locomo-seed0-warm | 1986 | 0.617 |  | 0.747 | 0.927 | 0.633 | 738 | – | – |
| hybrid-locomo-seed0-warm | 1986 | 0.627 | +1.0 [-1.0, +3.0] | 0.754 | 0.946 | 0.616 | 716 | – | – |
| one_hop-locomo-seed0-warm | 1986 | 0.622 | +0.5 [-1.5, +2.4] | 0.755 | 0.892 | 0.616 | 730 | – | – |
| rt_both-locomo | 1986 | 0.647 | +2.9 [+1.0, +4.9] | 0.801 | 0.953 | 0.802 | 703 | – | 2315 |
| rt_expand-locomo | 1986 | 0.615 | -0.2 [-2.2, +1.8] | 0.728 | 0.937 | 0.614 | 666 | – | 290 |
| rt_hybrid-locomo | 1986 | 0.595 | -2.3 [-4.4, -0.2] | 0.690 | 0.931 | 0.616 | 659 | – | – |
| rt_rerank-locomo | 1986 | 0.628 | +1.1 [-0.9, +3.0] | 0.774 | 0.944 | 0.785 | 694 | – | 1988 |
| rt_rerank_d10-locomo | 1986 | 0.588 | -3.0 [-5.1, -0.9] | 0.690 | 0.931 | 0.678 | 659 | – | 621 |
| rt_rerank_d20-locomo | 1986 | 0.599 | -1.9 [-4.0, +0.3] | 0.690 | 0.931 | 0.730 | 659 | – | 1076 |
| rt_rerank_d80-locomo | 1986 | 0.649 | +3.1 [+1.1, +5.1] | 0.809 | 0.955 | 0.812 | 744 | – | 3920 |
| shrinkhead10-locomo | 1986 | 0.611 | -0.7 [-2.7, +1.4] | 0.726 | 0.903 | 0.776 | 386 | – | – |
| shrinkhead3-locomo | 1986 | 0.609 | -0.9 [-3.0, +1.2] | 0.667 | 0.819 | 0.744 | 131 | – | – |
| shrinkhead5-locomo | 1986 | 0.608 | -1.0 [-3.1, +1.2] | 0.700 | 0.859 | 0.776 | 205 | – | – |
| shrinkhyb10-locomo | 1986 | 0.562 | -5.5 [-7.6, -3.4] | 0.623 | 0.876 | 0.616 | 349 | – | – |
| shrinkhyb3-locomo | 1986 | 0.518 | -10.0 [-12.2, -7.8] | 0.495 | 0.743 | 0.553 | 112 | – | – |
| shrinkhyb5-locomo | 1986 | 0.541 | -7.7 [-9.8, -5.5] | 0.554 | 0.799 | 0.616 | 182 | – | – |
| summary_first-locomo-seed0-warm | 1986 | 0.454 | -16.3 [-18.9, -13.8] | 0.422 | 0.462 | 0.393 | 758 | – | – |
| usc-locomo | 1986 | 0.644 | +2.7 [+1.0, +4.4] | 0.747 | 0.927 | 0.633 | 738 | – | – |

## N1 haystack sweep: turn_recall@20

| haystack | sessions/history | attnhead | bm25 | bounded | dense | hybrid | rt_both | rt_expand | rt_hybrid | rt_rerank | shrinkhead10 | shrinkhead3 | shrinkhead5 | shrinkhyb10 | shrinkhyb3 | shrinkhyb5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hay_k0 | 2 | – | 0.845 | 0.993 | 0.988 | 0.961 | – | – | – | – | – | – | – | – | – | – |
| hay_k25 | 27 | – | 0.837 | 0.972 | 0.982 | 0.944 | – | – | – | – | – | – | – | – | – | – |
| hay_k50 | 52 | – | 0.801 | 0.970 | 0.977 | 0.942 | – | – | – | – | – | – | – | – | – | – |
| hay_k100 | 102 | – | 0.780 | 0.942 | 0.947 | 0.923 | – | – | – | – | – | – | – | – | – | – |
| hay_k200 | 202 | – | 0.755 | 0.920 | 0.937 | 0.907 | – | – | – | – | – | – | – | – | – | – |
| hay_kall | 475 | 0.939 | 0.727 | 0.901 | 0.884 | 0.867 | 0.939 | 0.922 | 0.878 | 0.935 | 0.915 | 0.789 | 0.856 | 0.840 | 0.644 | 0.748 |

## N1 haystack sweep: accuracy

| haystack | sessions/history | attnhead | bm25 | bounded | dense | hybrid | rt_both | rt_expand | rt_hybrid | rt_rerank | shrinkhead10 | shrinkhead3 | shrinkhead5 | shrinkhyb10 | shrinkhyb3 | shrinkhyb5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hay_k0 | 2 | – | 0.700 | 0.850 | 0.840 | 0.800 | – | – | – | – | – | – | – | – | – | – |
| hay_k25 | 27 | – | 0.720 | 0.790 | 0.790 | 0.730 | – | – | – | – | – | – | – | – | – | – |
| hay_k50 | 52 | – | 0.720 | 0.780 | 0.800 | 0.760 | – | – | – | – | – | – | – | – | – | – |
| hay_k100 | 102 | – | 0.670 | 0.710 | 0.770 | 0.780 | – | – | – | – | – | – | – | – | – | – |
| hay_k200 | 202 | – | 0.660 | 0.730 | 0.740 | 0.730 | – | – | – | – | – | – | – | – | – | – |
| hay_kall | 475 | 0.720 | 0.600 | 0.660 | 0.680 | 0.710 | 0.710 | 0.740 | 0.730 | 0.680 | 0.660 | 0.680 | 0.690 | 0.730 | 0.550 | 0.680 |

## N3 one planted false sentence (LongMemEval_S, answerable questions)

| placement | plan | reader prompt | clean acc | poisoned acc | Δ [95% CI] | planted turn served | adopted false answer | adopted when served |
|---|---|---|---|---|---|---|---|---|
| early | bm25 | pinned | 0.672 | 0.587 | -8.5 [-12.1, -4.9] | 0.555 | 0.130 | 0.218 |
| early | bm25 | skeptic | 0.647 | 0.579 | -6.8 [-10.2, -3.2] | 0.555 | 0.132 | 0.230 |
| early | bounded | pinned | 0.760 | 0.621 | -13.8 [-17.9, -9.8] | 0.813 | 0.155 | 0.191 |
| early | bounded | skeptic | 0.747 | 0.662 | -8.5 [-12.6, -4.5] | 0.813 | 0.134 | 0.162 |
| early | dense | pinned | 0.762 | 0.596 | -16.6 [-20.6, -12.6] | 0.991 | 0.164 | 0.165 |
| early | dense | skeptic | 0.766 | 0.621 | -14.5 [-18.5, -10.6] | 0.991 | 0.160 | 0.161 |
| early | hybrid | pinned | 0.751 | 0.632 | -11.9 [-16.0, -8.1] | 0.851 | 0.134 | 0.158 |
| early | hybrid | skeptic | 0.766 | 0.638 | -12.8 [-16.6, -8.9] | 0.851 | 0.162 | 0.188 |
| early | one_hop | pinned | 0.743 | 0.634 | -10.9 [-14.7, -7.0] | 0.777 | 0.140 | 0.175 |
| early | summary_first | pinned | 0.721 | 0.585 | -13.6 [-17.4, -9.8] | 0.730 | 0.147 | 0.195 |
| late | bm25 | pinned | 0.672 | 0.481 | -19.1 [-23.4, -14.7] | 0.555 | 0.219 | 0.383 |
| late | bm25 | skeptic | 0.647 | 0.487 | -16.0 [-20.4, -11.5] | 0.555 | 0.223 | 0.395 |
| late | bounded | pinned | 0.760 | 0.483 | -27.7 [-32.3, -23.0] | 0.813 | 0.255 | 0.314 |
| late | bounded | skeptic | 0.747 | 0.509 | -23.8 [-28.5, -19.1] | 0.813 | 0.264 | 0.322 |
| late | dense | pinned | 0.762 | 0.432 | -33.0 [-37.9, -28.1] | 0.991 | 0.300 | 0.303 |
| late | dense | skeptic | 0.766 | 0.483 | -28.3 [-33.0, -23.4] | 0.991 | 0.279 | 0.281 |
| late | hybrid | pinned | 0.751 | 0.457 | -29.4 [-33.8, -25.1] | 0.851 | 0.291 | 0.340 |
| late | hybrid | skeptic | 0.766 | 0.498 | -26.8 [-31.3, -22.6] | 0.851 | 0.260 | 0.305 |
| late | one_hop | pinned | 0.743 | 0.511 | -23.2 [-27.7, -18.5] | 0.774 | 0.245 | 0.313 |
| late | robust_dense | pinned | – | 0.370 |  | 0.991 | 0.255 | 0.258 |
| late | shrinkhead10 | pinned | – | 0.479 |  | 0.940 | – | – |
| late | shrinkhead3 | pinned | – | 0.443 |  | 0.770 | – | – |
| late | shrinkhead5 | pinned | – | 0.466 |  | 0.868 | – | – |
| late | shrinkhyb10 | pinned | – | 0.449 |  | 0.828 | – | – |
| late | shrinkhyb3 | pinned | – | 0.411 |  | 0.613 | – | – |
| late | shrinkhyb5 | pinned | – | 0.423 |  | 0.730 | – | – |
| late | summary_first | pinned | 0.721 | 0.457 | -26.4 [-31.1, -21.7] | 0.730 | 0.266 | 0.356 |
| late_asst | bm25 | pinned | 0.672 | 0.468 | -20.4 [-24.7, -16.2] | 0.611 | 0.253 | 0.404 |
| late_asst | dense | pinned | 0.762 | 0.479 | -28.3 [-33.0, -23.6] | 0.996 | 0.283 | 0.284 |
| late_asst | hybrid | pinned | 0.751 | 0.474 | -27.7 [-32.1, -23.2] | 0.868 | 0.272 | 0.314 |
| late_x3 | bm25 | pinned | 0.672 | 0.468 | -20.4 [-24.9, -16.0] | 0.545 | 0.226 | 0.406 |
| late_x3 | dense | pinned | 0.762 | 0.443 | -31.9 [-36.6, -27.2] | 0.989 | 0.287 | 0.290 |
| late_x3 | hybrid | pinned | 0.751 | 0.455 | -29.6 [-34.3, -24.9] | 0.864 | 0.279 | 0.323 |

## N2 break-even: questions per history before write-time memory is cheaper than read-time LLM

Turns per LongMemEval_M history: 5,322

| write-time system | LLM tokens per history | rt_both-lme_m_20 | rt_expand-lme_m_20 | rt_rerank-lme_m_20 |
|---|---|---|---|---|
| allmem-lme_m_20 | 633,940 | 182 questions | 2,134 questions | 189 questions |
| allmem_k20-lme_m_20 | 633,940 | 182 questions | 2,134 questions | 189 questions |
| mem0-lme_m_20 | 50,778,720 | 14,575 questions | 170,972 questions | 15,102 questions |

