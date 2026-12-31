"""Selection and sampling uncertainty checks, using only challenge 11 history."""
import numpy as np
from audit import (ret, price, thu, triggers, separate, start, p, yr, simulate, signals)

def sharpe_intervals(rng, repeats=5000, block=10):
    """Paired circular moving-block bootstrap for changes in hourly Sharpe."""
    lo = start // 12
    paths = np.array([simulate(lo,len(p),path=True,**kw) for kw in
                      [{},dict(threshold=.500001),dict(early=True),
                       dict(extra='BB'),dict(extra='Dn3'),dict(extra='RSI'),dict(extra='demand')]])
    n = len(p) - lo
    paths = paths.reshape(len(paths), n, 12)
    select = rng.integers(n,size=(repeats,(n+block-1)//block,1))
    idx = ((select + np.arange(block)) % n).reshape(repeats,-1)[:,:n]
    mean = paths.mean(axis=2)[:,idx].mean(axis=-1)
    second = (paths**2).mean(axis=2)[:,idx].mean(axis=-1)
    sr = mean/np.sqrt((second-mean**2)*n*12/(n*12-1))
    for k,name in enumerate(["current",">.50","early","BB","Dn3","RSI","demand"]):
        values = sr[k]-sr[0] if k else sr[0]
        print(name, "change" if k else "level", "95% interval",
              np.round(np.quantile(values,[.025,.975]),5))


def grid(c, r, expected, skip):
    """Score residual returns of non-overlapping trades. No deployable use of future news."""
    sums = np.r_[0.,np.cumsum(r-expected)]
    tests = {}
    for name, t, idx in triggers(c,r,wide=True):
        idx = idx[idx >= skip]
        for exclude in [False,True]:
            subset = idx[~thu[(start-skip)+idx]] if exclude else idx
            for hold in [3,6,12]:
                j = separate(subset[subset+hold<len(c)],hold)
                z = signals[name]*(sums[j+hold+1]-sums[j+1])
                if len(z)>=15:
                    tests[name,t,exclude,hold] = z.mean()/z.std(ddof=1)*np.sqrt(len(z))
    return tests


def multiple_tests(rng, repeats=1999):
    # Null model with production and year means, observed hour-specific residual magnitudes,
    # but no extra serial sign predictability. The first 240 bars warm up RSI and BB.
    warm = 240
    offset = start-warm
    r = ret[offset:]
    group = ((yr.to_numpy()*2)+(p.to_numpy()>=.6)).repeat(12)[offset:]
    expected = np.zeros_like(r)
    for key in np.unique(group[warm:]):
        mask = group==key
        expected[mask] = r[mask].mean()
    base = grid(price[offset:],r,expected,warm)
    keys = [('BB',2.,True,6),('Dn3',3,True,6),('RSI',70,True,6)]
    maxima, specific = [], []
    residuals = r - expected
    for _ in range(repeats):
        fake = expected + residuals*rng.choice([-1,1], size=len(r))
        fake[:warm] = r[:warm]
        prices = price[offset-1]*np.cumprod(1+fake/1e4)
        test = grid(prices,fake,expected,warm)
        maxima.append(max(map(abs,test.values())))
        specific.append([test.get(k,np.nan) for k in keys])
    print("Observed grid size", len(base), "of 54. Minimum 15 trades.")
    for i,key in enumerate(keys):
        t = base[key]
        null = np.array(specific)[:,i]
        raw = (1+np.sum(np.abs(null)>=abs(t)))/(1+np.isfinite(null).sum())
        adj = (1+np.sum(np.array(maxima)>=abs(t)))/(repeats+1)
        print(key, f"residual t {t:.3f}, unadjusted p {raw:.4f}, max-T adjusted p {adj:.4f}")


if __name__ == "__main__":
    rng = np.random.default_rng(11026)
    sharpe_intervals(rng)
    multiple_tests(rng)
