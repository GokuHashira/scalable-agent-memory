# Review point 2: frozen setup, plan stability and reader noise

## How often does the reader flip when retrieval coverage is the same?

Test split. 'Same coverage': both bundles contain every gold session. 'Near-identical': also share at least 80% of their turns. Flip = one answer judged right, the other wrong.

| dataset | plan pair | same-coverage questions | flip rate [95% CI] | near-identical pairs | flip rate |
|---|---|---|---|---|---|
| lme_s | dense vs hybrid | 347 | 14.1% [10.7, 17.9] | 15 | 6.7% |
| lme_s | dense vs bounded | 342 | 9.9% [7.0, 13.2] | 107 | 4.7% |
| lme_s | dense vs one_hop | 333 | 9.9% [6.9, 13.2] | 92 | 8.7% |
| lme_s | hybrid vs bounded | 336 | 12.5% [8.9, 16.1] | 21 | 4.8% |
| lme_s | dense vs vref_dense | 365 | 8.5% [5.8, 11.5] | 363 | 8.5% |
| locomo | dense vs hybrid | 1051 | 19.1% [16.7, 21.6] | 1 | 0.0% |
| locomo | dense vs bounded | 975 | 19.5% [17.0, 21.9] | 1 | 0.0% |
| locomo | dense vs one_hop | 996 | 18.2% [15.8, 20.6] | 22 | 27.3% |
| locomo | hybrid vs bounded | 992 | 20.5% [17.9, 23.0] | 0 | nan% |

## Is there still a best plan?

Test split, the four strong plans. Reader-free first (turn recall@20, session recall@20), then accuracy; Δ accuracy is paired against dense.

| dataset | plan | turn recall@20 | session recall@20 | accuracy | Δ accuracy vs dense [95% CI] |
|---|---|---|---|---|---|
| lme_s | dense | 0.953 | 0.989 | 76.8 |  |
| lme_s | hybrid | 0.891 | 0.968 | 75.0 | -1.8 [-5.8, +2.0] |
| lme_s | bounded | 0.936 | 0.957 | 75.8 | -1.0 [-4.5, +2.5] |
| lme_s | one_hop | 0.924 | 0.945 | 74.5 | -2.2 [-5.8, +1.2] |
| lme_s | bm25 | 0.762 | 0.913 | 69.2 | -7.5 [-12.0, -3.2] |
| locomo | dense | 0.747 | 0.927 | 62.4 |  |
| locomo | hybrid | 0.751 | 0.947 | 62.7 | +0.4 [-2.0, +2.6] |
| locomo | bounded | 0.747 | 0.875 | 63.0 | +0.6 [-1.6, +3.0] |
| locomo | one_hop | 0.755 | 0.889 | 63.3 | +0.9 [-1.3, +3.2] |
| locomo | bm25 | 0.583 | 0.904 | 54.2 | -8.2 [-10.8, -5.6] |
| LongMemEval_M (100 q, all) | dense | 0.884 | 0.949 | 68.0 |  |
| LongMemEval_M (100 q, all) | hybrid | 0.867 | 0.940 | 71.0 | +3.0 [-5.0, +12.0] |
| LongMemEval_M (100 q, all) | bounded | 0.901 | 0.935 | 66.0 | -2.0 [-10.0, +6.0] |
| LongMemEval_M (100 q, all) | bm25 | 0.727 | 0.847 | 60.0 | -8.0 [-17.0, +0.0] |
