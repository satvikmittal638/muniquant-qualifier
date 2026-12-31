"""Recheck the supplied analysis independently against challenge 15 only.

Run with the workspace Python (numpy, pandas and scipy). No network calls.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from my_bot import Strategy, CLIP
from backtest15 import history

ROOT = Path(__file__).resolve().parent
h = pd.read_csv(ROOT/'prices_hourly.csv', parse_dates=['timestamp'])
n = pd.read_csv(ROOT/'news.csv', parse_dates=['timestamp','tradable_from_bar'])
d = pd.read_csv(ROOT/'prices_daily.csv', parse_dates=['date'])
D, N = len(d), len(h)
days = np.arange(D)
ix = np.arange(N)
hr = ix % 12
wd = d.date.dt.weekday.to_numpy()
mon, tue, wed, thu, fri = [wd == j for j in range(5)]
year = d.date.dt.year.to_numpy()
quarter = d.date.dt.to_period('Q').to_numpy()
old = (year >= 2021) & (year <= 2024)
new = year >= 2025
periods = [old, new, np.ones(D, bool)]
o = h.open.to_numpy()
c = h.close.to_numpy()
r = c/o - 1
rd = c[11::12]/o[::12]-1
prod = n.category.eq("PRODUCTION") & n.sentiment.eq("positive") & n.window.eq("pre_open")
pub = n.timestamp.dt.hour
n["bar"] = h.timestamp.searchsorted(n.tradable_from_bar)
n["day"] = n.bar // 12
has_prod = np.isin(days, n.day[prod])
morning = pub.between(8,11) & n.sentiment.eq("positive")
inv = morning & n.category.eq("INVENTORIES")
tp = morning & n.category.eq("TRADE_POLICY")
a = np.isin(days,n.day[inv])
b = np.isin(days,n.day[tp])
both = a & b
trigger = n[inv | tp].groupby("day").bar.max().reindex(days[both]).to_numpy()
sd = n.loc[n.category.eq("SUPPLY_DISRUPTION") & pub.between(14,18) & n.sentiment.eq("negative"),"bar"].to_numpy()
sd = sd[sd+2 < N]
fee = .00025
H = 2040
rng = np.random.default_rng(1515)


def summary(ret, groups=None):
    x = ret * 1e4
    t = np.sqrt(len(x))*x.mean()/x.std(ddof=1)
    s = f"n={len(x):4d} mean={x.mean():+7.2f}bp t={t:+5.2f} hit={(x>0).mean():5.1%}"
    if groups is not None:
        means = pd.Series(x).groupby(groups).mean()
        s += f" quarters positive {sum(means>0)}/{len(means)}"
    return s


def score(x):
    return np.mean(x) / np.std(x) * H**.5


def signals():
    y = pd.Series(c)
    for k, w in {
        "Fri long": fri.astype(float).repeat(12),
        "Mon short": -mon.astype(float).repeat(12),
        "Fri-Mon": (fri*1.-mon*1.).repeat(12),
        "Mon19": -(mon.repeat(12)&(hr==11)).astype(float),
        "Tue08": (tue.repeat(12)&(hr==0)).astype(float),
        "Mon19+Tue08": 1.*(tue.repeat(12)&(hr==0))-1.*(mon.repeat(12)&(hr==11)),
        "Follow first hour": np.sign(r[::12]).repeat(12)*(hr>0),
        "Follow Thu only": np.sign(r[::12]).repeat(12)*(hr>0)*thu.repeat(12),
        "Fade previous day": np.r_[0,-np.sign(rd[:-1])].repeat(12),
        "Momentum 12": np.sign(y.diff(12).shift().fillna(0).to_numpy()),
        "SMA 6/24": np.sign((y.rolling(6).mean()-y.rolling(24).mean()).shift().fillna(0).to_numpy()),
    }.items():
        yield k, w
    diff = y.diff()
    u, v = diff.clip(lower=0), -diff.clip(upper=0)
    for z in [u,v]:
        z.iloc[14] = z.iloc[1:15].mean()
        z.iloc[:14] = np.nan
    rs = u.ewm(alpha=1/14, adjust=False).mean()/v.ewm(alpha=1/14, adjust=False).mean()
    value = 100 - 100/(1+rs)
    zval = (y-y.rolling(24).mean())/y.rolling(24).std(ddof=0)
    for name, z, level in [("RSI 30/70",value-50,20),("Z24 2",zval,2)]:
        for mode in ["inside exit","center exit"]:
            pos = 0
            w = np.zeros(N)
            for i, s in enumerate(z.to_numpy()[:-1]):
                if abs(s)>=level:
                    pos = -np.sign(s)
                elif mode=="inside exit" or pos*s>=0:
                    pos = 0
                w[i+1] = pos
            yield name+" "+mode, w


def verify():
    assert np.array_equal(o[1:],c[:-1]) and np.array_equal(d.close,c[11::12])
    assert np.array_equal(d.open,o[::12])
    assert not np.any(h[['open','high','low','close']].to_numpy() % .5)
    print("Bars, days, news, distinct text", N,D,len(n),n.headline.nunique())
    print("Daily closes by period")
    for mask in [d.date < '2024-10-01', old, new, year==2026]:
        print(d.date[mask].iloc[0].date(),d.date[mask].iloc[-1].date(),d.close[mask].min(),d.close[mask].max())
    print(pd.crosstab([n.category,n.window],n.sentiment))
    print("Morning positive day counts, both, expected, phi:",a.sum(),b.sum(),both.sum(),
          round(a.sum()*b.sum()/D,2),round(np.corrcoef(a,b)[0,1],4))
    for j in range(4):
        m=(a.astype(int)+b*2)==j
        print(("Neither","Inventory only","Policy only","Both")[j],summary(c[11::12][m]/o[4::12][m]-1))
    print("Morning pair, gross simple returns")
    for length in [1,4,8,12,"close"]:
        end = trigger + length - 1 if length!="close" else trigger//12*12+11
        x = c[end]/o[trigger]-1
        print(length,summary(x,quarter[both]))
        if length in [12, "close"]:
            for y in range(2021,2027):
                z = year[both] == y
                print("  ",y,summary(x[z],quarter[both][z]))
            print("   after entry and exit costs",summary((1+x)*(1-fee)/(1+fee)-1,quarter[both]))
    print("Additional return from close through hour 12",summary(c[trigger+11]/c[trigger//12*12+11]-1))
    print("Fri",summary(rd[fri]),"Mon",summary(rd[mon]))
    print("Mon January-June",summary(rd[mon&(d.date.dt.month<=6).to_numpy()]))
    print("Mon July-December",summary(rd[mon&(d.date.dt.month>=7).to_numpy()]))
    print("Prior day correlation",round(np.corrcoef(rd[1:],rd[:-1])[0,1],5))
    print("Historical gross/net SR170 and positive quarters, then full gross/net SR170")
    for label,w in signals():
        gross=w*r
        net=gross-fee*np.abs(np.diff(w,prepend=0))
        line=f"{label:23s}"
        for m in periods:
            g, k = [z[m.repeat(12)] for z in (gross,net)]
            line+=f"  {score(g):+5.2f}/{score(k):+5.2f}"
            if not m.all():
                qg,qn=[pd.Series(z).groupby(quarter[m].repeat(12)).sum() for z in [g,k]]
                line+=f" ({sum(qg>0):2d}/{sum(qn>0):2d})"
        print(line)


def regime():
    rs = r.reshape(-1,12)
    print("Production effect on daily returns, simple basis points")
    for m in periods[:2]:
        for day, label in [(thu,"Thu"),(~thu,"other")]:
            no,yes = [rd[m&day&f] for f in [~has_prod, has_prod]]
            print(year[m][0],label,"absent",summary(no),"present",summary(yes))
        for state in [o[::12]<1600,o[::12]>=1600]:
            print("   Thu price group", "<1600" if state[-1] else ">=1600",
                  [(len(x),round(x.mean()*1e4,1)) for x in (rd[m&thu&state&f] for f in [~has_prod,has_prod])])
        ts = rs[m&thu]
        print("Thu variance ratio",round(rd[m&thu].var()/ts.var(axis=0).sum(),2))
        z = rs.copy()
        for flag in [has_prod,~has_prod]:
            z[m&thu&flag] -= z[m&thu&flag].mean(axis=0)
        for name, matrix in [("raw",rs),("Thu group means removed",z)]:
            ar = matrix.ravel()
            past = pd.Series(np.log1p(ar)).rolling(12).sum().shift().fillna(0).to_numpy()
            mom = np.sign(np.round(past, 12))*ar
            print("   Momentum",name,"SR170",round(score(mom[m.repeat(12)]),2),
                  "Thu share of PnL",round(mom[(m&thu).repeat(12)].sum()/mom[m.repeat(12)].sum(),3))
    for year0 in [2021,2022,2023,2024,2025,2026]:
        idx=sd[year[sd//12]==year0]
        print(year0,"Supply 3h",summary(c[idx+2]/o[idx]-1,quarter[idx//12]))
    print("Quarterly gross statistics")
    print("Quarter   Prod absent-present bp  Thu VR   Supply 3h bp   MOM12 SR170")
    mom = dict(signals())["Momentum 12"] * r
    for q in sorted(set(quarter[old|new])):
        m = quarter==q
        idx = sd[m[sd//12]]
        vr=rd[m&thu].var()/rs[m&thu].var(axis=0).sum()
        spread=1e4*(rd[m&~has_prod].mean()-rd[m&has_prod].mean())
        print(f"{q}   {spread:15.2f}           {vr:4.2f}     {1e4*(c[idx+2]/o[idx]-1).mean():7.2f}       {score(mom[m.repeat(12)]):+6.2f}")
    # Descriptive single change fits. Each series and breakpoint is estimated separately.
    print("Best split by least squares and share of full-period variance explained")
    for name,when,val in [
        ("Supply",sd//12,c[sd+2]/o[sd]-1),
        ("Thu production absent",days[thu&~has_prod],rd[thu&~has_prod]),
        ("Thu production present",days[thu&has_prod],rd[thu&has_prod]),
        ("Thu follow",days[thu],np.sign(rs[thu,0])*(c[11::12][thu]/o[1::12][thu]-1)),
        ("Momentum",days,mom.reshape(-1,12).sum(1))]:
        def fit(group):
            return 1-sum(len(y)*y.var() for y in [val[group],val[~group]])/(len(val)*val.var())
        cuts=days[260:-260:5]
        best=max(cuts,key=lambda k:fit(when<k))
        vol=np.sqrt(pd.Series(r*r).rolling(60).mean().shift().to_numpy()[::12])
        print(name,d.date.iloc[best].date(),"best, 2025, price<1600, vol>40bp",
              np.round([fit(when<best),fit((year<2025)[when]),fit(o[::12][when]<1600),fit(vol[when]>.004)],4))




def news_scan():
    # Compare 54 headline cells at five horizons, clustering repeated stories by day.
    print("News scan in 2025-26. Tests are descriptive and can overlap.")
    tests = []
    for (cat, sent, win), frame in n.groupby(["category","sentiment","window"]):
        for horizon in [1,3,6,8,12]:
            i = frame.bar.to_numpy()
            i = i[(i+horizon<=N)&(i>=12*days[new][0])]
            values = c[i+horizon-1]/o[i]-1
            x = pd.Series(values).groupby(i//12).mean().to_numpy()
            stat = x.mean()/x.std(ddof=1)*np.sqrt(len(x))
            prob = tdist.sf(abs(stat),len(x)-1)*2
            tests.append((prob,cat,sent,win,horizon,len(x),stat))
    for pval,cat,sent,win,horizon,size,stat in sorted(tests)[:5]:
        print(f"{cat}/{sent}/{win} {horizon}h, {size} days, t={stat:+.2f}, adjusted p={min(1,pval*len(tests)):.3f}")
    print("Specific claims, raw event counts")
    for cat,sg,win,horizon in [("MACRO","negative","pre_open",1),("PHYSICAL_DEMAND","positive","intraday",6),("SUPPLY_DISRUPTION","positive","pre_open",3)]:
        group = n[(n.category==cat)&(n.sentiment==sg)&(n.window==win)]
        for mask in [old,new]:
            idx = group.bar.to_numpy()
            idx = idx[idx+horizon<=N]
            idx = idx[mask[idx//12]]
            print(cat,sg,win,year[mask][0],summary(c[idx+horizon-1]/o[idx]-1))
    # Extra tests of distorted clusters. At each bar all features are known at the open.
    features = []
    for cat,win in [("PRODUCTION","intraday"),("PRODUCTION","after_close"),
                    ("SUPPLY_DISRUPTION","pre_open"),("SUPPLY_DISRUPTION","after_close")]:
        for sent in ["negative","positive"]:
            group = n[(n.category==cat)&(n.window==win)&(n.sentiment==sent)]
            base = group.groupby("bar").strength.agg(["size","max"])
            previous = np.isin(days-1, group.day)
            for horizon in [1,3,6,12]:
                idx = base.index.to_numpy()
                idx = idx[(idx+horizon<=N)&(idx>=12)]
                prior = o[idx]/o[idx-12]-1
                for label,which in [("all",idx>=0),("burst",base.loc[idx,"size"].to_numpy()>=2),
                                   ("streak",previous[idx//12]),("strong",base.loc[idx,"max"].to_numpy()>=.7),
                                   ("after up",prior>0),("after down",prior<0)]:
                    ids = idx[which]
                    move = c[ids+horizon-1]/o[ids]-1
                    x = pd.Series(move).groupby(ids//12).mean()
                    sub = [x[mask[x.index]] for mask in [old,new]]
                    if min(map(len,sub))<15:
                        continue
                    t1,t2 = [v.mean()/v.std()*np.sqrt(len(v)) for v in sub]
                    features.append((min(abs(t1),abs(t2)) if t1*t2>0 else 0,cat,sent,win,label,horizon,t1,t2,len(sub[1])))
    print("Extra tests with at least 15 days per period",len(features))
    for _,cat,sent,win,label,k,t1,t2,size in sorted(features,reverse=True)[:5]:
        print(f"{cat}/{sent}/{win} {label} {k}h, t early/late {t1:+.2f}/{t2:+.2f}, late n={size}")


def targets():
    # Preserve the original base strategy for the earlier reports.
    prev=pd.Series(rd).shift().to_numpy()
    early=d.date.dt.month.to_numpy()<=6
    base=2*fri.astype(int)-2*(mon&~early)-(mon&early&(prev>0))
    base-=1*(tue&(d.open.pct_change(3).to_numpy()>0))
    live=base.repeat(12)
    live[(hr==0)&tue.repeat(12)]=3*(prev[tue]<0)
    live-=((hr>=6)&wed.repeat(12))*(1+(o[6::12]>o[::12]).repeat(12))
    vol=np.sqrt(pd.Series(np.log1p(r)**2).rolling(60).mean().shift().to_numpy()[::12])
    for t in trigger:
        live[t:(t//12+1)*12]=[3,4,4,4,5][wd[t//12]]
    live=np.where((vol>.004).repeat(12),np.sign(live)*((abs(live)+1)//2),live)
    pair = np.zeros(N,bool)
    longer = np.zeros(N,bool)
    extension = np.zeros(N,int)
    for t in trigger:
        pair[t:(t//12+1)*12] = True
        longer[t:t+12] = True
        extension[t:t+12] = live[t]
    base = 2*(fri*1-mon*1).repeat(12)
    tuesday = np.where((hr==0)&tue.repeat(12),3,0)
    fade = -np.sign(np.r_[0.,rd[:-1]]).repeat(12)
    rsi = dict(signals())["RSI 30/70 center exit"]
    yield "Base bot",live
    yield "Base + next morning",np.where(longer&~pair,extension,live)
    yield "No Wed shorts",np.where(wed.repeat(12)&~pair,0,live)
    yield "No Tue shorts",np.where(tue.repeat(12)&(live<0),0,live)
    yield "Base + RSI",np.where(pair,live,live+rsi)
    yield "Base + prior fade",np.where(pair,live,live+fade)
    yield "Pair 4 lots",4*pair
    yield "Pair 12h",4*longer
    yield "Fri/Mon 2 lots",base
    yield "Pair + Fri/Mon",np.where(pair,4,base)
    yield "Add Tue open",np.where(pair,4,base+tuesday)
    yield "Also prior fade",np.where(pair,4,base+tuesday+fade)


def rolling(w, clip=CLIP):
    # Parallel independent starts, each flat with 1M. A fresh run cannot trade its opening bar.
    start = days[:D-169]*12
    equity = np.full(len(start),1e6)
    pos = np.zeros(len(start))
    trades = np.zeros(len(start))
    sumr, sums = np.zeros(len(start)), np.zeros(len(start))
    for j in range(H):
        i = start+j
        target = w[i] if j else np.zeros_like(pos)
        cap = np.minimum(20, np.floor(equity/(25*o[i]*(1+fee))))
        target = np.clip(target,-cap,cap)
        qty = np.clip(target-pos,-clip,clip)
        trades += (pos!=0)&(pos*(pos+qty)<=0)
        pos += qty
        pnl = 25*(pos*(c[i]-o[i])-abs(qty)*fee*o[i])
        if j==H-1:
            pnl -= 25*abs(pos)*fee*c[i]
            trades += pos!=0
        ret = pnl/equity
        sumr += ret
        sums += ret*ret
        equity += pnl
    return sumr/np.sqrt(sums-sumr**2/H), equity/1e6-1, trades


def blocks(w):
    # Fixed-rule sensitivity. Flip five-day blocks of gross PnL and leave charges in place.
    # Bootstrap whole blocks of net hourly returns, including the zero hours.
    pos, eq = 0, 1e6
    parts = []
    for i in range(N):
        change = min(CLIP, max(-CLIP, w[i]-pos)) if i else 0
        pos += change
        gain = 25*pos*(c[i]-o[i])
        cost = 25*abs(change)*o[i]*fee + (25*abs(pos)*c[i]*fee if i==N-1 else 0)
        parts.append((gain/eq,cost/eq))
        eq += gain-cost
    gross,fees = np.array(parts)[12:].reshape(-1,60,2).transpose(2,0,1)
    for label,sl in [("Full",slice(None)), ("Late",slice(-104,None))]:
        g,f = gross[sl],fees[sl]
        x = g-f
        B = len(x)
        draw = rng.integers(B,size=(10000,34))
        sr_sum = x.sum(1)[draw].sum(1)
        sr_sq = (x*x).sum(1)[draw].sum(1)
        boot = sr_sum/np.sqrt(sr_sq-sr_sum**2/H)
        flips = rng.choice([-1.,1.],size=(10000,B)) @ g.sum(1)-f.sum()
        print(label, "bootstrap 170-day SR170 p05/median/p95",np.round(np.percentile(boot,[5,50,95]),2),
              "sign-flip same or higher",(flips>=x.sum()).sum(),"/ 10000")


def portfolios():
    print("SR170 on 1,397 rolling starts. The 9 disjoint windows are aligned to the last date.")
    results = {}
    for name,w in targets():
        sr,ret,trades = rolling(w)
        results[name]=sr
        chunks=sr[::-170][::-1]
        print(f"{name:20} min/median/max {sr.min():+.2f}/{np.median(sr):+.2f}/{sr.max():+.2f}, "+
              f"positive {(sr>0).mean():.1%}, minimum trades {int(trades.min())}, "+
              f"latest return {ret[-1]:+.2%}, latest trades {int(trades[-1])}")
        print("  disjoint",np.round(chunks,2))
        if name=="Base bot":
            assert trades[-1]==149 and abs(ret[-1]-.0384)<.00005
            blocks(w)
    for name in ["Base + next morning","Base + RSI","Base + prior fade"]:
        delta = results[name]-results["Base bot"]
        print(name,"median SR170 change, early and late",np.round([np.median(delta[3:877]),np.median(delta[-351:])],3))


if __name__ == "__main__":
    verify()
    regime()
    news_scan()
    portfolios()
