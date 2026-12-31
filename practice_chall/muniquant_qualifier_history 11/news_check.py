"""Screen recent news buckets with tradability alignment and week-clustered uncertainty."""
import numpy as np
import pandas as pd
from scipy.stats import t
from audit import d, n, p, recent, ret, yr

def screen(repeats=4999):
    dates = d.loc[recent, "date"]
    week = dates.dt.to_period("W").factorize()[0]
    year = yr[recent].to_numpy()
    prod = (p[recent] >= .6).to_numpy()
    remainder = np.cumsum(ret.reshape(-1,12)[recent,::-1],axis=1)[:,::-1]
    names = ["category","sentiment","window"]
    items = list(n.groupby(names))
    prod_key = ("PRODUCTION","positive","pre_open")
    items.append((("PRODUCTION","positive","pre_open >=.60"),n[
        (n.category=="PRODUCTION") & (n.sentiment=="positive") &
        (n.window=="pre_open") & (n.strength>=.60)]))
    results = []
    weights = []
    for key,bucket in items:
        # For pre-open/after-close this is a day-level presence versus absence contrast.
        # For intraday, compare each first arrival to no arrival yet at the same hour.
        arrival = bucket.tradable_from_bar
        first = arrival.dt.hour.groupby(arrival.dt.normalize()).min().reindex(dates,fill_value=99).to_numpy()-8
        group = year*2 if key[:2] == prod_key[:2] and key[2].startswith("pre_open") else year*2+prod
        w = np.zeros_like(remainder)
        xy = np.zeros(len(dates))
        xx = np.zeros(len(dates))
        for hour in np.unique(first[first<12]):
            for g in np.unique(group):
                mask = (group==g) & (first>=hour)
                if not mask.any():
                    continue
                indicator = (first[mask]==hour).astype(float)
                x = indicator-indicator.mean()
                y = remainder[mask,hour]
                w[mask,hour] = x
                xy[mask] += x*(y-y.mean())
                xx[mask] += x*x
        weights.append(w/xx.sum())
        effect = xy.sum()/xx.sum()
        scores = np.bincount(week,weights=xy-effect*xx)
        se = np.linalg.norm(scores)/xx.sum()*np.sqrt(len(scores)/(len(scores)-1))
        prob = 2*t.sf(abs(effect/se),len(scores)-1)
        results.append(dict(bucket=" ".join(key), days=int((first<12).sum()), bp=effect,
                            t=effect/se, p=prob, corrected=min(1,prob*len(items))))
    # Joint conditional permutation for the 53 buckets other than pre-open
    # positive production. Shuffle entire daily paths within year and production flag.
    other = [i for i,row in enumerate(results) if not row["bucket"].startswith("PRODUCTION positive pre_open")]
    w = np.array(weights)[other]
    used = np.any(w!=0,axis=0)
    design = w[:,used]
    group = year*2+prod
    sets = [np.flatnonzero(group==g) for g in np.unique(group)]
    rng = np.random.default_rng(116)
    null = []
    for lo in range(0,repeats,100):
        idx = np.empty((min(100,repeats-lo),len(group)),dtype=int)
        for a in sets:
            idx[:,a] = rng.permuted(np.broadcast_to(a,(len(idx),len(a))),axis=1)
        null.append(remainder[idx][:,used]@design.T)
    null = np.concatenate(null)
    obs = design @ remainder[used]
    assert np.allclose(obs,[results[i]["bp"] for i in other])
    scale = null.std(axis=0)
    maximum = np.max(abs(null/scale),axis=1)
    for i,score in zip(other,abs(obs/scale)):
        results[i]["permutation_max_p"] = (1+(maximum>=score).sum())/(repeats+1)
    return pd.DataFrame(results).sort_values("p")


if __name__=="__main__":
    print(screen().to_string(index=False,float_format=lambda x:f"{x:.5f}"))
