"""Two-stage retrieval and ranking, with strictly forward labels."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import coo_matrix


def shopping(seed=18, n=1600):
    r = np.random.default_rng(seed)
    u = np.repeat(np.arange(n), 65)
    category = r.integers(0, 12, n)[u]
    cat = np.where(r.random(len(u)) < 0.75, category, r.integers(0, 12, len(u)))
    sku = 25 * cat + (r.zipf(1.32, len(u)) - 1) % 25
    return pd.DataFrame(
        dict(
            u=u,
            i=sku,
            day=r.integers(0, 97, len(u)),
            event=r.choice(
                ["view", "addtocart", "transaction"], len(u), p=[0.69, 0.14, 0.17]
            ),
        )
    )


def retail(path):
    frame = pd.read_csv(path, usecols=["timestamp", "visitorid", "itemid", "event"])
    frame["day"] = (frame.timestamp - frame.timestamp.min()) // 86400000
    return frame.rename(columns={"visitorid": "u", "itemid": "i"})[
        ["u", "i", "day", "event"]
    ]


def update(matrix, other):
    """Weighted implicit normal equations. Bound memory by nonzeros per chunk."""
    matrix = matrix.tocsr()
    dim = other.shape[1]
    gram = other.T @ other + 0.35 * np.eye(dim)
    factors = np.zeros((matrix.shape[0], dim))
    ptr = matrix.indptr
    start = 0
    while start < matrix.shape[0]:
        end = min(
            matrix.shape[0],
            start + 4096,
            max(
                start + 1,
                int(np.searchsorted(ptr, ptr[start] + 16384, side="right") - 1),
            ),
        )
        left, right = ptr[start], ptr[end]
        rows = np.flatnonzero(np.diff(ptr[start : end + 1]))
        if rows.size:
            chosen = other[matrix.indices[left:right]]
            extra = 3 * np.log1p(matrix.data[left:right])
            offsets = ptr[start + rows] - left
            lhs = gram + np.add.reduceat(
                (chosen * extra[:, None])[:, :, None] * chosen[:, None, :],
                offsets,
                axis=0,
            )
            rhs = np.add.reduceat(chosen * (1 + extra[:, None]), offsets, axis=0)
            factors[start + rows] = np.linalg.solve(lhs, rhs[..., None])[..., 0]
        start = end
    return factors


def als(x):
    """Return factors separately. Never allocate a full user-by-catalog score table."""
    items = np.random.default_rng(62).normal(0, 0.1, (x.shape[1], 12))
    xt = x.T.tocsr()
    for _ in range(4):
        users = update(x, items)
        items = update(xt, users)
    return users, items


def top(row, k=30):
    # Break ties by ascending internal ID even at the truncation boundary.
    if len(row) <= k:
        return np.argsort(-row, kind="stable")
    threshold = np.partition(row, len(row) - k)[-k]
    greater = np.flatnonzero(row > threshold)
    equal = np.flatnonzero(row == threshold)[: k - len(greater)]
    return np.r_[greater[np.argsort(-row[greater], kind="stable")], equal]


def candidates(events, cut, min_events=1, buyers_only=False):
    history = events[events.day < cut]
    catalog = history.groupby("i").size()
    catalog = catalog[catalog >= min_events].index
    history = history[history.i.isin(catalog)]
    users = pd.Index(np.sort(history.u.unique()))
    if users.empty:
        raise ValueError("No qualifying history")
    future = events[events.day.between(cut, cut + 6) & events.event.eq("transaction")]
    # Preserve future purchases outside the historical catalog in the denominator.
    truth = future[future.u.isin(users)].groupby("u").i.apply(set).to_dict()
    weights = history.event.map({"view": 1.0, "addtocart": 3.0, "transaction": 5.0})
    coords = (users.get_indexer(history.u), catalog.get_indexer(history.i))
    shape = (len(users), len(catalog))
    x = coo_matrix((weights, coords), shape=shape).tocsr()
    binary = x.sign()
    freq = np.asarray(binary.sum(axis=0)).ravel()
    popular = top(freq)
    scaled = binary.multiply(1 / np.sqrt(freq)).tocsr()
    user_factor, item_factor = als(x)
    # Fit all history. Score only the returning buyers for the conditional ranking task.
    selected = (
        users.get_indexer(sorted(truth)) if buyers_only else np.arange(len(users))
    )
    if len(selected) == 0:
        raise ValueError("No returning buyers")
    recent = (
        history[history.u.isin(users[selected])].groupby(["u", "i"]).day.max().to_dict()
    )
    blocks = []
    step = max(1, min(64, 2000000 // len(catalog)))
    transpose = scaled.T.tocsr()
    for start in range(0, len(selected), step):
        batch = selected[start : start + step]
        # Cosine neighbors via the sparse user space. Remove self-similarity.
        affinity = (((x[batch] @ transpose) @ scaled) - x[batch]).toarray()
        affinity[np.abs(affinity) < 1e-10] = 0
        latent = user_factor[batch] @ item_factor.T
        values = x[batch].toarray()
        for j, u in enumerate(batch):
            pool = np.unique(np.r_[top(affinity[j]), top(latent[j]), popular])
            uid = users[u]
            sku = catalog.values[pool]
            lag = [cut - recent[(uid, i)] if (uid, i) in recent else 999 for i in sku]
            blocks.append(
                np.column_stack(
                    [
                        np.full(len(pool), uid),
                        sku,
                        freq[pool],
                        affinity[j, pool],
                        latent[j, pool],
                        values[j, pool],
                        lag,
                        np.full(len(pool), x.indptr[u + 1] - x.indptr[u]),
                        np.isin(sku, list(truth.get(uid, set()))),
                    ]
                )
            )
    frame = pd.DataFrame(
        np.vstack(blocks),
        columns="user sku pop together als past lag breadth label".split(),
    )
    frame.attrs["catalog"] = len(catalog)
    frame.attrs["eligible"] = len(users)
    return frame, truth, pd.Series(freq, index=catalog)


def individual(rankings, truth, k=10):
    weights = 1 / np.log2(np.arange(2, k + 2))
    for user, items in rankings.items():
        relevant = truth.get(user)
        if not relevant:
            continue
        flags = np.isin(items[:k], list(relevant))
        yield (
            user,
            flags.sum() / len(relevant),
            flags @ weights[: len(flags)] / weights[: min(k, len(relevant))].sum(),
        )


def evaluate(rankings, truth, freq, k=10):
    scored = list(individual(rankings, truth, k))
    if not scored:
        raise ValueError("No eligible holdout buyers")
    shown = [i for u, *_ in scored for i in rankings[u][:k]]
    prob = (freq + 1) / (freq.sum() + len(freq))
    return (
        len(scored),
        *np.mean(np.array(scored)[:, 1:], axis=0),
        len(set(shown)) / len(freq),
        -np.log2(prob[shown]).mean(),
    )


METHODS = {
    "pop": "Popularity",
    "together": "Co-occurrence",
    "als": "Implicit ALS",
    "ranker": "LightGBM",
}
FEATURES = ["pop", "together", "als", "past", "lag", "breadth"]


def train_model(train):
    if train.label.sum() < 10 or train.label.nunique() != 2:
        raise ValueError("Insufficient purchase examples")
    model = LGBMClassifier(
        n_estimators=65, num_leaves=13, random_state=75, n_jobs=1, verbosity=-1
    )
    return model.fit(train[FEATURES], train.label)


def score_window(data, cut, minimum, model):
    test, truth, freq = candidates(data, cut, minimum, True)
    test["ranker"] = model.predict_proba(test[FEATURES])[:, 1]
    metrics = []
    summary = []
    for method, title in METHODS.items():
        ordered = test.sort_values(
            ["user", method, "sku"], ascending=[True, False, True]
        )
        leaders = ordered.groupby("user").head(10)
        ranks = leaders.sku.astype(int).groupby(leaders.user).apply(list).to_dict()
        metrics.extend((cut, u, title, r, n) for u, r, n in individual(ranks, truth))
        n, r, nd, cov, nov = evaluate(ranks, truth, freq)
        summary.append(
            f"| {cut} | {test.attrs['eligible']:,} | {len(freq):,} | {n:,} | {title} | {r:.2%} | {nd:.4f} | {cov:.2%} | {nov:.2f} |"
        )
    return metrics, summary


def intervals(frame):
    """Resample distinct users jointly across weeks and methods."""
    pivot = frame.pivot(
        index=["user", "cut"], columns="model", values=["recall", "ndcg"]
    )
    if pivot.isna().any().any():
        raise ValueError("Incomplete paired results")
    sums = pivot.groupby(level=0).sum()
    counts = pivot.groupby(level=0).size().to_numpy()
    rng = np.random.default_rng(2026)
    values = sums.to_numpy()
    draws = []
    for _ in range(1000):
        sample = rng.integers(len(counts), size=len(counts))
        draws.append(values[sample].sum(axis=0) / counts[sample].sum())
    draws = pd.DataFrame(draws, columns=sums.columns)
    return pivot.mean(), draws


def estimate(avg, draws):
    low, high = np.quantile(draws, [0.025, 0.975])
    return f"{avg:.4f} [{low:.4f}, {high:.4f}]"


def main():
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()
    parser.add_argument("--events")
    args = parser.parse_args()
    public = bool(args.events)
    data = retail(args.events) if public else shopping()
    minimum = 3 if public else 1
    if data.day.max() < 96:
        raise ValueError("Incomplete final week")
    model = train_model(candidates(data, 60, minimum, True)[0])
    observations, windows = [], []
    for day in [69, 76, 83, 90]:
        rows, summary = score_window(data, day, minimum, model)
        observations.extend(rows)
        windows.extend(summary)
    frame = pd.DataFrame(
        observations, columns=["cut", "user", "model", "recall", "ndcg"]
    )
    average, draws = intervals(frame)
    title = "Retailrocket" if public else "Synthetic data"
    unique = frame.user.nunique()
    lines = [
        f"# {title} | Predicting next-week purchases",
        "",
        f"{unique:,} distinct returning buyers across {len(frame) // 4:,} buyer-weeks. Each week includes only shoppers who purchased in the next seven days.",
        "",
        "Point estimates average buyer-weeks. Brackets give 95% intervals from 1,000 paired user bootstraps. Training variation is excluded.",
        "",
        "| Ranking | Recall@10 | NDCG@10 | NDCG@10 difference from popularity |",
        "| --- | ---: | ---: | ---: |",
    ]
    for name in METHODS.values():
        delta = average["ndcg"][name] - average["ndcg"]["Popularity"]
        lines.append(
            f"| {name} | {estimate(average['recall'][name], draws['recall'][name])} | {estimate(average['ndcg'][name], draws['ndcg'][name])} | {estimate(delta, draws['ndcg'][name] - draws['ndcg']['Popularity'])} |"
        )
    lines += [
        "",
        "![Four-week ranking quality](chart.png)",
        "",
        "## Weekly windows",
        "",
        "| Start day | Prior shoppers | Items | Buyers | Ranking | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
        *windows,
        "",
        "Products absent from the catalog count as misses. Coverage and novelty describe lists shown in this buyer-only evaluation. A randomized test would be needed to estimate additional purchases.",
    ]
    if unique < 100:
        lines.insert(3, "Fewer than 100 independent buyers. Withhold model selection.")
    out = Path("reports")
    out.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True)
    for metric, ax in zip(["recall", "ndcg"], axes):
        for j, name in enumerate(METHODS.values()):
            low, high = np.quantile(draws[metric][name], [0.025, 0.975])
            ax.hlines(j, low, high, color="#176962", lw=3)
            ax.scatter(average[metric][name], j, color="#102b38", zorder=3)
        ax.set_yticks(range(4), METHODS.values())
        ax.set_xlabel(metric.upper() + "@10")
        ax.set_xlim(left=0)
        ax.grid(axis="x", alpha=0.2)
        ax.margins(y=0.2)
    fig.suptitle(f"{title} | {unique:,} returning buyers across four weeks")
    fig.tight_layout()
    fig.savefig(out / "chart.png", dpi=140)
    (out / "results.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
