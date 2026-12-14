# Synthetic store · next-week purchases

858 returning buyers in the test window.

| Method | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |
| --- | ---: | ---: | ---: | ---: |
| Popularity | 25.4% | 0.125 | 3.3% | 6.38 |
| Co-occurrence | 31.4% | 0.159 | 61.0% | 8.13 |
| Implicit ALS | 54.5% | 0.324 | 58.3% | 7.80 |
| LightGBM | 47.4% | 0.339 | 98.7% | 7.24 |

![Ranking quality](chart.png)

Advance to an online test only if rank quality beats the baseline without collapsing coverage.
