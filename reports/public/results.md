# Retailrocket subset · next-week purchases

3 returning buyers in the test window.

| Method | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 0.0% | 0.000 | 1.7% | 6.93 |
| Co-occurrence | 16.7% | 0.073 | 3.3% | 8.79 |
| Implicit ALS | 0.0% | 0.000 | 4.3% | 7.93 |
| LightGBM | 0.0% | 0.000 | 4.3% | 8.32 |

![Ranking quality](chart.png)

Advance to an online test only if rank quality beats the baseline without collapsing coverage.

## Source

Retailrocket and Roman Zykov · [Events](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Filtered first-period catalog and user sample. This example report uses the same license.

Archive SHA-256 `b605e916a9379585d4a0a3f3c76abe7e5be4ed178b73d969e89061a2340ae191`
