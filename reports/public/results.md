# Retailrocket | Predicting next-week purchases

495 distinct returning buyers across 536 buyer-weeks. Each week includes only shoppers who purchased in the next seven days.

Point estimates average buyer-weeks. Brackets give 95% intervals from 1,000 paired user bootstraps. Training variation is excluded.

| Ranking | Recall@10 | NDCG@10 | NDCG@10 difference from popularity |
| --- | ---: | ---: | ---: |
| Popularity | 0.0072 [0.0018, 0.0143] | 0.0024 [0.0006, 0.0046] | 0.0000 [0.0000, 0.0000] |
| Co-occurrence | 0.0794 [0.0592, 0.1020] | 0.0440 [0.0320, 0.0567] | 0.0417 [0.0293, 0.0545] |
| Implicit ALS | 0.0571 [0.0396, 0.0767] | 0.0400 [0.0279, 0.0543] | 0.0377 [0.0257, 0.0517] |
| LightGBM | 0.1241 [0.0989, 0.1502] | 0.1030 [0.0823, 0.1250] | 0.1006 [0.0799, 0.1228] |

![Four-week ranking quality](chart.png)

## Weekly windows

| Start day | Prior shoppers | Items | Buyers | Ranking | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 69 | 636,752 | 83,374 | 136 | Popularity | 0.00% | 0.0000 | 0.01% | 10.42 |
| 69 | 636,752 | 83,374 | 136 | Co-occurrence | 10.15% | 0.0491 | 1.28% | 17.01 |
| 69 | 636,752 | 83,374 | 136 | Implicit ALS | 6.77% | 0.0469 | 0.16% | 11.36 |
| 69 | 636,752 | 83,374 | 136 | LightGBM | 13.83% | 0.1322 | 0.91% | 14.22 |
| 76 | 723,749 | 89,717 | 132 | Popularity | 0.00% | 0.0000 | 0.01% | 10.45 |
| 76 | 723,749 | 89,717 | 132 | Co-occurrence | 5.30% | 0.0280 | 1.18% | 17.01 |
| 76 | 723,749 | 89,717 | 132 | Implicit ALS | 4.67% | 0.0305 | 0.13% | 11.37 |
| 76 | 723,749 | 89,717 | 132 | LightGBM | 11.13% | 0.0859 | 0.83% | 14.51 |
| 83 | 798,894 | 95,047 | 142 | Popularity | 0.00% | 0.0000 | 0.01% | 10.49 |
| 83 | 798,894 | 95,047 | 142 | Co-occurrence | 9.42% | 0.0583 | 1.23% | 17.18 |
| 83 | 798,894 | 95,047 | 142 | Implicit ALS | 6.98% | 0.0530 | 0.13% | 11.43 |
| 83 | 798,894 | 95,047 | 142 | LightGBM | 14.52% | 0.1089 | 0.87% | 14.62 |
| 90 | 884,168 | 101,150 | 126 | Popularity | 3.04% | 0.0100 | 0.01% | 10.55 |
| 90 | 884,168 | 101,150 | 126 | Co-occurrence | 6.64% | 0.0393 | 1.05% | 17.31 |
| 90 | 884,168 | 101,150 | 126 | Implicit ALS | 4.23% | 0.0278 | 0.11% | 11.41 |
| 90 | 884,168 | 101,150 | 126 | LightGBM | 9.84% | 0.0826 | 0.74% | 14.62 |

Products absent from the catalog count as misses. Coverage and novelty describe lists shown in this buyer-only evaluation. A randomized test would be needed to estimate additional purchases.

## Source

Retailrocket and Roman Zykov · [Events](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Rebuilt the eligible catalog at each cutoff from prior events. This example report uses the same license.

Archive SHA-256 `b605e916a9379585d4a0a3f3c76abe7e5be4ed178b73d969e89061a2340ae191`
