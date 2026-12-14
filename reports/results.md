# Synthetic data | Predicting next-week purchases

1,550 distinct returning buyers across 3,518 buyer-weeks. Each week includes only shoppers who purchased in the next seven days.

Point estimates average buyer-weeks. Brackets give 95% intervals from 1,000 paired user bootstraps. Training variation is excluded.

| Ranking | Recall@10 | NDCG@10 | NDCG@10 difference from popularity |
| --- | ---: | ---: | ---: |
| Popularity | 0.2400 [0.2269, 0.2522] | 0.1193 [0.1119, 0.1262] | 0.0000 [0.0000, 0.0000] |
| Co-occurrence | 0.3231 [0.3096, 0.3381] | 0.1732 [0.1652, 0.1817] | 0.0540 [0.0423, 0.0666] |
| Implicit ALS | 0.5475 [0.5314, 0.5611] | 0.3321 [0.3212, 0.3417] | 0.2129 [0.2016, 0.2239] |
| LightGBM | 0.5193 [0.5041, 0.5342] | 0.3660 [0.3530, 0.3778] | 0.2467 [0.2345, 0.2575] |

![Four-week ranking quality](chart.png)

## Weekly windows

| Start day | Prior shoppers | Items | Buyers | Ranking | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 69 | 1,600 | 300 | 891 | Popularity | 23.46% | 0.1201 | 3.33% | 6.36 |
| 69 | 1,600 | 300 | 891 | Co-occurrence | 32.91% | 0.1828 | 60.33% | 8.06 |
| 69 | 1,600 | 300 | 891 | Implicit ALS | 54.47% | 0.3394 | 53.67% | 7.76 |
| 69 | 1,600 | 300 | 891 | LightGBM | 52.36% | 0.3724 | 99.67% | 7.85 |
| 76 | 1,600 | 300 | 906 | Popularity | 24.99% | 0.1201 | 3.33% | 6.37 |
| 76 | 1,600 | 300 | 906 | Co-occurrence | 30.26% | 0.1637 | 58.33% | 8.08 |
| 76 | 1,600 | 300 | 906 | Implicit ALS | 52.10% | 0.3238 | 53.67% | 7.77 |
| 76 | 1,600 | 300 | 906 | LightGBM | 48.85% | 0.3570 | 99.33% | 7.86 |
| 83 | 1,600 | 300 | 863 | Popularity | 22.11% | 0.1122 | 3.33% | 6.38 |
| 83 | 1,600 | 300 | 863 | Co-occurrence | 34.78% | 0.1877 | 58.67% | 8.10 |
| 83 | 1,600 | 300 | 863 | Implicit ALS | 58.08% | 0.3412 | 56.33% | 7.79 |
| 83 | 1,600 | 300 | 863 | LightGBM | 54.38% | 0.3737 | 99.33% | 7.79 |
| 90 | 1,600 | 300 | 858 | Popularity | 25.42% | 0.1247 | 3.33% | 6.38 |
| 90 | 1,600 | 300 | 858 | Co-occurrence | 31.38% | 0.1587 | 61.00% | 8.13 |
| 90 | 1,600 | 300 | 858 | Implicit ALS | 54.50% | 0.3242 | 58.33% | 7.80 |
| 90 | 1,600 | 300 | 858 | LightGBM | 52.28% | 0.3613 | 99.00% | 7.71 |

Products absent from the catalog count as misses. Coverage and novelty describe lists shown in this buyer-only evaluation. A randomized test would be needed to estimate additional purchases.
