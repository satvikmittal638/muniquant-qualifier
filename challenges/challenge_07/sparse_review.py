"""Challenge 7. Pre-open news tails and opening liquidity, excluding 13:00–17:00.
Shuffle subsequent returns across matching quarter/weekday cells and adjust for
the largest absolute statistic across all eligible predictors and intervals.
"""
from audit import N, days, news, h, op, cl, np, pd, post, pre, alltime, slot, sharpes

def predictors():
    data = {}
    for (cat, window, sign), df in news[news.window != 'intraday'].groupby(
            ['category','window','sentiment']):
        assert (df.bar % 12 == 0).all()
        for tail in (False, True):
            sel = df[df.strength > .75] if tail else df
            data[(cat, window, sign, 'tail' if tail else 'any')] = np.bincount(
                sel.day, minlength=N)>0
    for feature in ('avg_spread_usd','volume_lots'):
        opening = h[feature].iloc[::12]
        prior = opening.shift().rolling(60, min_periods=40)
        data[('OPEN',feature,'high','tail')] = (opening>prior.quantile(.9)).to_numpy()
        data[('OPEN',feature,'low','tail')] = (opening<prior.quantile(.1)).to_numpy()
    return data

def scan(mask, count=20000, seed=171):
    periods = [(8,11),(8,13),(9,13),(17,20)]
    keys = predictors()
    labels = [key for key in keys if keys[key][mask].sum()>=12]
    X = np.column_stack([keys[k] for k in labels])[mask].astype(float)
    Y = np.column_stack([1e4*(cl[b-9::12]/op[a-8::12]-1) for a,b in periods])[mask]
    # An 08:00 bar's completed volume and spread cannot be traded until 09:00.
    valid = np.array([[key[0]!='OPEN' or a>=9 for a,b in periods] for key in labels])
    idx = days[mask]
    codes = pd.factorize(idx.to_period('Q').astype(str)+idx.weekday.astype(str))[0]
    groups = [np.flatnonzero(codes==v) for v in np.unique(codes)]
    var = np.zeros(valid.shape)
    for g in groups:
        X[g] -= X[g].mean(0)
        Y[g] -= Y[g].mean(0)
        var += np.outer((X[g]**2).sum(0),(Y[g]**2).sum(0))/max(len(g)-1,1)
    valid &= var>0
    scale = valid / np.sqrt(np.where(valid,var,1))
    stat = (X.T@Y)*scale
    rng = np.random.default_rng(seed)
    maxima = []
    for start in range(0,count,200):
        n = min(count-start,200)
        perm = np.empty((n,len(idx)),int)
        for g in groups:
            perm[:,g] = g[rng.random((n,len(g))).argsort(axis=1)]
        z = (Y[perm].transpose(0,2,1).reshape(-1,len(idx))@X).reshape(n,len(periods),-1)
        maxima.extend(np.abs(z*scale.T).max((1,2)))
    print('days, eligible, shuffles',len(idx),valid.sum(),count)
    for label, subset in [('all',valid),('analyst tails',np.array(
            [k[0]=='ANALYST_RESEARCH' and k[3]=='tail' for k in labels])[:,None]&valid),
            ('opening',np.array([k[0]=='OPEN' for k in labels])[:,None]&valid)]:
        if not subset.any():
            print(label, 'no eligible cells')
            continue
        i,j = np.unravel_index(np.argmax(abs(stat)*subset),stat.shape)
        p = (1+np.sum(np.array(maxima)>=abs(stat[i,j])))/(count+1)
        a,b = periods[j]
        indicator = keys[labels[i]]
        strat = slot(indicator,a,b)*np.sign(stat[i,j])
        print(label, labels[i], (a,b), 'n', indicator[mask].sum(), 'z', round(stat[i,j],3),
              'adjusted p', round(p,5), 'net SR 2022–24, May25+',sharpes(strat)[[1,3]].round(2))

if __name__ == '__main__':
    for period in (pre, post, alltime):
        scan(period)
