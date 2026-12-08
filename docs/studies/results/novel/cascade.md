# Adaptive evidence budget: small head-selected bundle first, full bundle only on "not available"

Test split. Tokens are evidence tokens read per question (a fallback reads both bundles).

| dataset | small bundle | fallback rate | accuracy | Δ vs dense [95% CI] | small only | tokens (dense) |
|---|---|---|---|---|---|---|
| lme_s | top 3 by heads | 14.8% | 75.5 | -1.2 [-5.0, +2.5] | 71.5 | 567 (1569) |
| lme_s | top 5 by heads | 11.8% | 77.5 | +0.8 [-2.8, +4.2] | 75.8 | 872 (1569) |
| lme_s | top 10 by heads | 9.0% | 75.5 | -1.2 [-5.0, +2.2] | 74.2 | 1564 (1569) |
| locomo | top 3 by heads | 29.8% | 61.0 | -1.4 [-3.3, +0.6] | 61.2 | 342 (738) |
| locomo | top 5 by heads | 26.6% | 61.6 | -0.8 [-2.7, +1.3] | 61.3 | 394 (738) |
| locomo | top 10 by heads | 23.2% | 60.4 | -2.0 [-4.0, +0.0] | 61.0 | 550 (738) |
