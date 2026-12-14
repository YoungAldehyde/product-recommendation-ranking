# Which products should fill ten recommendation slots?

A store wants to help returning shoppers find products they will buy next week. This project builds a shortlist, ranks it and checks how many future purchases appear in the first ten positions.

**Public data decision — hold.** The [Retailrocket run](reports/public/results.md) left just three eligible buyers after the catalog, history and test-window filters. One shopper can move the average by up to 33 percentage points. There is too little evidence here to choose a model. The next test should widen the catalog and report several prespecified weekly windows.

**What the simulation shows.** Among the simulated buyers, ALS retrieved 54.5% of the products they later bought. LightGBM retrieved 47.4%, but put relevant products closer to the top on average (NDCG 0.339 versus 0.324). This suggests testing LightGBM on a short shelf and ALS on a longer list once a larger sample is available.

![How early relevant items appear in the ranked list](reports/chart.png)

**[Open the model comparison](reports/results.md)** · [Labels and bias](docs/labels.md) · [Online test](docs/experiment.md)

| Step | What happens |
| --- | --- |
| Find candidates | Combine products often viewed together, an implicit-feedback ALS model and popular products. |
| Rank the shortlist | LightGBM learns from product popularity, recent activity, item similarity and shopper history. |
| Check future purchases | At a later cutoff, rebuild the candidates using only history then available. Compare all four lists against the same next-week buyers. |

Recall measures the share of relevant products found. NDCG rewards finding them early. Coverage measures how much of the eligible catalog the lists expose. Novelty measures how rarely the items appeared historically. An obscure item can score well on novelty and still be a poor suggestion.

The example simulates category preferences, revisits and purchases. Rankings reflect what this generator rewards. Before testing with shoppers, I would break results out by history length and measure the share of future purchases missing from every candidate source.

## Reproduce the public check

Run `python public_sample.py` to fetch the published events file in temporary storage. It writes aggregate results to `reports/public/`. The command below is the manual alternative.

Download [Retailrocket events](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) separately and run `python run.py --events data/events.csv`. Credit to Retailrocket and Roman Zykov under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Source rows are excluded. To bound the exercise, the loader keeps the 600 products and 3,000 shoppers with the most events in the first 60 days, then follows those IDs for 97 days. This favors active shoppers and established products. A sparse sample can be too small to train.

## Run it

Use Python 3.11 in a fresh virtual environment. The default run uses seeded synthetic data and needs no account.

```sh
python -m pip install -r requirements.txt
python run.py
python -m pytest -q
```

Open [the generated report](reports/results.md) or see the [latest verification run](https://github.com/YoungAldehyde/product-recommendation-ranking/actions).

## 한국어 요약

쇼핑몰 추천 영역 10칸에 어떤 상품을 넣을지 비교합니다. 과거 행동으로 후보를 만들고, 이후 7일 동안 실제로 구매한 상품이 얼마나 상단에 나왔는지 평가합니다. 공개 데이터에서 조건에 맞는 구매자는 3명뿐이라 모델 선택은 보류했습니다.
