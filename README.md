# Which products belong in the first ten recommendations?

**Take LightGBM into a controlled test.** In four weeks of Retailrocket data, its top ten captured an average of **12.41%** of a returning buyer's next-week purchases. The same measure was 7.94% for co-occurrence, 5.71% for implicit ALS and 0.72% for popularity.

Only people who went on to buy something enter this comparison. The 495 distinct buyers contribute 536 buyer-weeks. These results tell us how well the list anticipates a purchase. Estimating whether it causes a purchase requires a randomized test that includes nonbuyers.

![Retailrocket buyers. Top-ten recall and ranking quality with 95% intervals](reports/public/chart.png)

[Weekly results](reports/public/results.md) · [Who counted and why](docs/labels.md) · [Online test plan](docs/experiment.md)

## How the comparison works

1. Use the first 60 days to generate features and the following seven days to label purchases. Fit a LightGBM ranker and keep it fixed.
2. At the start of each evaluation week, rebuild the catalog and candidate sources from prior events. Combine up to 30 suggestions each from popularity, co-occurrence and implicit ALS.
3. Rank the same shortlist four ways. A purchase outside the shortlist counts as a miss. Recall@10 rewards finding items anywhere in the first ten, while NDCG@10 also rewards putting them near the top.

LightGBM scored 0.1030 on NDCG@10, a gain of 0.1006 over popularity (paired 95% interval 0.0799 to 0.1228). The intervals resample people 1,000 times and keep their weeks together. They exclude model training variation.

The best list still missed most future purchases. Before investing in another ranker, measure how many of those purchases ever made the shortlist. Then compare purchases per eligible visitor and catalog coverage in the live test.

## Synthetic data

In the [simulated store](reports/results.md), ALS scored higher for top-ten recall and LightGBM put more relevant items near the top. The simulated preferences determine this trade-off.

![Synthetic data, top-ten recommendation metrics](reports/chart.png)

## Data and credit

[Retailrocket events](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) by Retailrocket and Roman Zykov, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The public report credits the source and records the archive hash.

## Reproduce it

Use Python 3.11 in a fresh environment. Run the first three commands for the synthetic example and tests. The last command downloads the public dataset into temporary storage and writes aggregate results to `reports/public/`. No source rows are committed.

```sh
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
python public_sample.py
```

[See the verification runs](https://github.com/YoungAldehyde/product-recommendation-ranking/actions)

## 한국어 요약

다음 주에 구매한 기존 고객 495명을 4주간 평가했습니다. LightGBM 추천 상위 10개가 실제 구매 상품의 평균 12.41%를 포함했습니다. 매출 증가 효과는 구매하지 않은 방문자까지 포함한 무작위 실험으로 확인해야 합니다.
