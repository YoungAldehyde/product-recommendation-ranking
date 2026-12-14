import numpy as np
import pandas as pd
from run import candidates,shopping,evaluate


def test_no_future_features():
    d = shopping(n=35)
    a,_,_ = candidates(d,60)
    d.loc[d.day>=60,'event']='view'
    b,_,_ = candidates(d,60)
    pd.testing.assert_frame_equal(a.drop(columns='label'),b.drop(columns='label'))


def test_retrieval_miss_stays_in_denominator():
    n,recall,ndcg,cov,_ = evaluate({1:[2,1]}, {1:{2,3}},np.ones(4),2)
    assert n==1 and recall==.5 and cov==.5
    assert 0<ndcg<1


def test_order():
    assert evaluate({1:[2,1]}, {1:{2}},np.ones(4),2)[2]==1
