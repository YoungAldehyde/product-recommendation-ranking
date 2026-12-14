"""Two-stage retrieval and ranking, with strictly forward labels."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.sparse import csr_matrix, coo_matrix


def shopping(seed=18,n=1600):
    r = np.random.default_rng(seed)
    u = np.repeat(np.arange(n),65)
    category = r.integers(0,12,n)[u]
    cat = np.where(r.random(len(u))<.75,category,r.integers(0,12,len(u)))
    sku = 25*cat+(r.zipf(1.32,len(u))-1)%25
    return pd.DataFrame(dict(u=u,i=sku,day=r.integers(0,97,len(u)),
                             event=r.choice(['view','addtocart','transaction'],len(u),p=[.69,.14,.17])))


def retail(path):
    d = pd.read_csv(path,usecols=['timestamp','visitorid','itemid','event'])
    d['day'] = (d.timestamp-d.timestamp.min())//86400000
    past = d[d.day<60]
    items = past.itemid.value_counts().head(600).index
    users = past.loc[past.itemid.isin(items),'visitorid'].value_counts().head(3000).index
    d['u'],d['i'] = users.get_indexer(d.visitorid),items.get_indexer(d.itemid)
    return d[(d.u>=0)&(d.i>=0)&(d.day<97)]


def update(matrix,other):
    """Solve one weighted implicit ALS half-step with a fixed ridge penalty."""
    gram = other.T@other+.35*np.eye(other.shape[1])
    factors = np.zeros((matrix.shape[0],other.shape[1]))
    for row in range(matrix.shape[0]):
        a,b = matrix.indptr[row:row+2]
        chosen = other[matrix.indices[a:b]]
        extra = 3*np.log1p(matrix.data[a:b])
        lhs = gram+(chosen.T*extra)@chosen
        factors[row] = np.linalg.solve(lhs,chosen.T@(1+extra))
    return factors


def als(x):
    items = np.random.default_rng(62).normal(0,.1,(x.shape[1],12))
    for _ in range(4):
        users = update(x,items)
        items = update(x.T.tocsr(),users)
    return users@items.T


def top(row,k=10):
    return np.argsort(-row,kind='stable')[:k]


def candidates(events,cut):
    history = events[events.day<cut]
    future = events[events.day.between(cut,cut+6)&events.event.eq('transaction')]
    labels = future.groupby('u').i.apply(set).to_dict()
    shape = (int(history.u.max()+1),int(history.i.max()+1))
    weights = history.event.map({'view':1.,'addtocart':3.,'transaction':5.})
    x = coo_matrix((weights,(history.u,history.i)),shape=shape).tocsr()
    binary = x.sign()
    freq = np.asarray(binary.sum(axis=0)).ravel()
    popular = top(freq,30)
    counts = (binary.T@binary).toarray()
    sim = counts/np.sqrt(np.maximum(1,np.outer(freq,freq)))
    np.fill_diagonal(sim,0)
    affinity = np.asarray(x@sim)
    latent = als(x)
    recent = history.groupby(['u','i']).day.max().to_dict()
    values = x.toarray()
    blocks = []
    for u in np.unique(history.u):
        pool = np.unique(np.concatenate([top(affinity[u],30),top(latent[u],30),popular]))
        lag = [cut-recent.get((u,i),-100) if (u,i) in recent else 999 for i in pool]
        blocks.append(np.column_stack([np.full(len(pool),u),pool,freq[pool],
            affinity[u,pool],latent[u,pool],values[u,pool],lag,np.full(len(pool),x[u].nnz),
            np.isin(pool,list(labels.get(u,set())))]))
    df = pd.DataFrame(np.vstack(blocks),columns='user sku pop together als past lag breadth label'.split())
    return df,labels,freq


def evaluate(rankings,truth,freq,k=10):
    hits,discounted,shown = [],[],[]
    discounts = 1/np.log2(np.arange(2,k+2))
    for u,items in rankings.items():
        if not truth.get(u):
            continue
        relevant = truth[u]
        flags = np.isin(items[:k],list(relevant))
        hits.append(flags.sum()/len(relevant))
        discounted.append(flags@discounts[:len(flags)]/discounts[:min(k,len(relevant))].sum())
        shown.extend(items[:k])
    if not shown:
        raise ValueError('No eligible holdout buyers')
    prob = (freq+1)/(freq.sum()+len(freq))
    return len(hits),np.mean(hits),np.mean(discounted),len(set(shown))/len(freq),-np.log2(prob[shown]).mean()


def compare(d):
    train,_,_ = candidates(d,60)
    test,truth,freq = candidates(d,90)
    features = ['pop','together','als','past','lag','breadth']
    if train.label.sum()<10:
        raise ValueError('Too few candidate purchases for the ranker')
    model = LGBMClassifier(n_estimators=65,num_leaves=13,random_state=75,n_jobs=1,verbosity=-1)
    model.fit(train[features],train.label)
    test['ranker'] = model.predict_proba(test[features])[:,1]
    rows = {}
    for method in ['pop','together','als','ranker']:
        ordered = test.sort_values(['user',method,'sku'],ascending=[True,False,True])
        leaders = ordered.groupby('user').head(10)
        rankings = leaders.sku.astype(int).groupby(leaders.user).apply(list).to_dict()
        rows[method] = evaluate(rankings,truth,freq)
    return rows


def main():
    import matplotlib.pyplot as plt
    parser = argparse.ArgumentParser()
    parser.add_argument('--events')
    args = parser.parse_args()
    rows = compare(retail(args.events) if args.events else shopping())
    label = 'Retailrocket subset' if args.events else 'Synthetic store'
    lines = [f'# {label} · next-week purchases','',f"{rows['pop'][0]:,} returning buyers in the test window.",
             '','| Method | Recall@10 | NDCG@10 | Coverage | Novelty (bits) |',
             '| --- | ---: | ---: | ---: | ---: |']
    names = ['Popularity','Co-occurrence','Implicit ALS','LightGBM']
    for name,(_,recall,ndcg,coverage,novelty) in zip(names,rows.values()):
        lines.append(f'| {name} | {recall:.1%} | {ndcg:.3f} | {coverage:.1%} | {novelty:.2f} |')
    out = Path('reports')
    out.mkdir(exist_ok=True)
    fig,ax = plt.subplots(figsize=(7,3))
    ax.barh(names,[r[2] for r in rows.values()],color=['#9ca3af','#6e899d','#42788a','#13604d'])
    ax.set_xlabel('NDCG at 10 · higher means earlier relevant products')
    fig.tight_layout()
    fig.savefig(out/'chart.png')
    lines += ['','![Ranking quality](chart.png)','',
              'Advance to an online test only if rank quality beats the baseline without collapsing coverage.']
    (out/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
