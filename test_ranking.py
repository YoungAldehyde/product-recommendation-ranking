import numpy as np
import pandas as pd
from run import candidates, shopping, evaluate


def test_no_future_features():
    d = shopping(n=35)
    a, _, _ = candidates(d, 60)
    d.loc[d.day >= 60, "event"] = "view"
    b, _, _ = candidates(d, 60)
    pd.testing.assert_frame_equal(a.drop(columns="label"), b.drop(columns="label"))


def test_retrieval_miss_stays_in_denominator():
    n, recall, ndcg, cov, _ = evaluate({1: [2, 1]}, {1: {2, 3}}, np.ones(4), 2)
    assert n == 1 and recall == 0.5 and cov == 0.5
    assert 0 < ndcg < 1


def test_order():
    assert evaluate({1: [2, 1]}, {1: {2}}, np.ones(4), 2)[2] == 1


def test_sparse_factors():
    from scipy.sparse import csr_matrix
    from run import update, als

    x = csr_matrix([[1.0, 0.0], [0.0, 0.0], [1.0, 3.0]])
    factors = update(x, np.eye(2))
    extra = 3 * np.log(2.0)
    assert np.isclose(factors[0, 0], (1 + extra) / (1.35 + extra))
    assert not factors[1].any()
    users, items = als(x)
    assert users.shape == (3, 12) and items.shape == (2, 12)
    assert np.isfinite(users @ items.T).all()


def test_catalog_exclusion_and_outside_purchase():
    frame = pd.DataFrame(
        {
            "u": [5] * 5,
            "i": [100, 100, 100, 200, 300],
            "day": [1, 2, 3, 4, 8],
            "event": ["view"] * 4 + ["transaction"],
        }
    )
    test, truth, _ = candidates(frame, 7, 3, True)
    assert test.sku.tolist() == [100] and truth[5] == {300} and test.label.sum() == 0


def test_ranker_without_future_features():
    from run import train_model, FEATURES

    train = candidates(shopping(n=250), 60, 1, True)[0]
    model = train_model(train)
    assert "label" not in model.feature_name_
    assert np.isfinite(model.predict_proba(train[FEATURES])).all()
