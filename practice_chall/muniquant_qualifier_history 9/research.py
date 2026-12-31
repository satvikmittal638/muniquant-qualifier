"""Challenge 9 diagnostics. Run locally. No network calls, no other datasets."""
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from my_bot import ROOT, Strategy, history
from backtest import SESSION, CAPITAL, FEE, LOT, replay, sharpe

OUT = ROOT / "research"
OUT.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR",str(Path(tempfile.gettempdir())/"mq9-plots"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

h = pd.read_csv(ROOT/"prices_hourly.csv")
n = pd.read_csv(ROOT/"news.csv")
stamp = pd.to_datetime(h.timestamp)
days = stamp[::12].reset_index(drop=True)
N = len(days)
T = np.arange(len(h))
op = h.open.to_numpy()
cl = h.close.to_numpy()
price = np.r_[op,cl[-1]]
r = np.log(cl/op)*10000
R = r.reshape(-1,12)
D = np.log(cl[11::12] / op[::12])*10000  # preserve zero moves exactly for sign filters
dates = days.dt.strftime("%Y-%m-%d").to_numpy()
ix = pd.Index(h.timestamp).get_indexer(n.tradable_from_bar)
n["sign"] = np.where(n.sentiment=="positive",1,-1)
keys = ["category","window","sentiment"]
LATE = int(np.searchsorted(dates,"2024-07-01"))


def past(values,lag):
    out = np.roll(values,lag)
    out[:lag] = 0
    return out


def before(bars,skip=0):
    """Log return, up to but excluding bar t-skip, zero during warm-up."""
    out = np.zeros(len(T))
    out[skip+bars:] = 1e4*np.log(op[bars:len(T)-skip]/op[:len(T)-skip-bars])
    return out


def forward(bars):
    out = np.full(len(T),np.nan)
    out[:len(T)-bars+1] = (price[bars:]/price[:-bars]-1)*1e4
    return out


def corr(a,b):
    return np.corrcoef(a,b)[0,1]


def acf(x,k):
    return corr(x[:-k],x[k:])


def hac_t(values,day,lag=5):
    """Newey-West on daily sums of centered event outcomes, retaining zero-event days."""
    u = np.bincount(day,weights=values-values.mean(),minlength=N)
    s = u@u + 2*sum((1-j/(lag+1))*(u[:-j]@u[j:]) for j in range(1,lag+1))
    return values.sum()/np.sqrt(s) if s>0 else np.nan


def bh(p):
    idx = np.argsort(p)
    ranks = np.arange(1,len(p)+1)
    out = np.empty(len(p))
    out[idx] = np.minimum.accumulate((p[idx]*len(p)/ranks)[::-1])[::-1].clip(0,1)
    return out


def diagnose_news():
    n.groupby(keys).size().rename("count").to_csv(OUT/"headline_counts.csv")
    print("headlines, distinct text, beyond last bar",len(n),n.headline.nunique(),(ix<0).sum())
    energy = (n.category=="ENERGY_COSTS") & (n.window=="intraday") & (n.sign==-1)
    fwd = forward(6)
    a = ix[energy]
    a = a[(a>=0)&np.isfinite(fwd[a])]
    dates6 = stamp.iloc[a]
    half = dates6.dt.year.astype(str)+" H"+np.where(dates6.dt.month<=6,"1","2")
    f = pd.DataFrame(dict(half=half.to_numpy(),bps=fwd[a])).groupby("half").bps.agg(["size","mean","std"])
    f["se"] = f["std"]/np.sqrt(f["size"])
    f["t"] = f["mean"]/f.se
    f.to_csv(OUT/"energy_half_year.csv")
    print(f.round(2))
    out = []
    for horizon in [1,3,6,12,24]:
        y = forward(horizon)
        # Match the HOUR of entry, excluding incomplete forward outcomes.
        # 60 prior trading days, using only observations completed by entry.
        bg = pd.DataFrame(y.reshape(-1,12)).rolling(60,min_periods=20).mean().shift(math.ceil(horizon/12))
        adj = y-bg.to_numpy().ravel()
        for label,start,end in [("full",0,N),("2024+",np.searchsorted(dates,"2024-01-01"),N),
                                ("post",LATE,N),("early",0,LATE)]:
            for tags, group in n.groupby(keys):
                z = ix[group.index]
                z = z[(z>=12*start)&(z+horizon<=12*end)&np.isfinite(y[z])]
                raw = y[z]
                rawt = raw.mean()*np.sqrt(len(raw))/raw.std(ddof=1)
                z = z[np.isfinite(adj[z])]
                t = hac_t(adj[z],z//12)
                out.append([label,*tags,horizon,len(raw),raw.mean(),rawt,len(z),adj[z].mean(),t,
                            2*stats.norm.sf(abs(t))])
    tbl = pd.DataFrame(out,columns=["era",*keys,"hours","n","bps","raw_t","n_adj","adjusted_bps","HAC_t","p"])
    tbl["q_270"] = tbl.groupby("era").p.transform(lambda p:bh(p.to_numpy()))
    tbl.to_csv(OUT/"event_scan.csv",index=False)
    print(tbl.query("era=='full' & category=='ENERGY_COSTS' & window=='intraday' & sentiment=='negative'").round(2).to_string(index=False))
    for era in ["2024+","post"]:
        q = tbl[tbl.era==era].sort_values('p')
        print(q.head(6).round(4).to_string(index=False))
        print("BH q < .05",sum(q.q_270<.05))
    micro = []
    for (cat,w),group in n.groupby(keys[:2]):
        z = ix[group.index]
        valid = (z>=1)&(z<len(r)-1)
        z = z[valid]
        s = (group.sign*group.strength).to_numpy()[valid]
        row = [cat,w,len(z),corr(s,r[z-1]),corr(s,r[z]),corr(s,r[z+1])]
        for col in ["volume_lots","avg_spread_usd"]:
            vals = h[col].to_numpy()
            ex = vals-vals.reshape(-1,12).mean(0)[T%12]
            row += [ex[z+j].mean() for j in [-1,0,1]]
        micro.append(row)
    pd.DataFrame(micro,columns=["category","window","n","r_before","r_at","r_after","v_before","v_at","v_after","spread_before","spread_at","spread_after"]).to_csv(OUT/"micro.csv",index=False)
    vol = h.volume_lots.to_numpy()
    intraday = T%12>0
    active = np.bincount(ix[ix>=0],minlength=len(T))>0
    for x in [active,~active]:
        mask=intraday & x
        print('Intraday bars',mask.sum(),'mean lots',vol[mask].mean().round(2),'std bps',r[mask].std().round(2))
    print("Prior volume residual / next return",corr((vol-vol.reshape(-1,12).mean(0)[T%12])[:-1],r[1:]).round(4))
    return f


def cycles():
    ans = []
    for year in [0,*range(2020,2027)]:
        which = days.dt.year==year if year else np.ones(N,bool)
        d = D[which]
        x = R[which].ravel()
        ans.append([year,len(d),100*np.expm1(d.sum()/1e4),acf(x,1),*[acf(d,k) for k in [1,2,3,8,12]]])
    f = pd.DataFrame(ans,columns=["year","days","buy_hold_pct","hour_lag1","lag1","lag2","lag3","lag8","lag12"])
    f.to_csv(OUT/"cycles.csv",index=False)
    print(f.round(4).to_string(index=False))
    print("Variance ratios",[(k,round(pd.Series(r).rolling(k).sum().var()/(k*r.var(ddof=1)),3)) for k in [12,24,36,48,60,120]])
    print("Day components",acf(R[:,0],3),acf(R[:,1:].sum(1),3),acf(R[:,1:].sum(1),8))
    print("Hourly x lag-3-day",np.round([corr(D[:-3],v[3:]) for v in R.T],3))
    print("Rolling correlations (all eligible timestamps)")
    for k,skip in [(12,36),(48,0)]:
        for dur in [6,12,24]:
            y = forward(dur)
            print(k,skip,dur,[round(corr(before(k,skip)[a:b-dur+1],y[a:b-dur+1]),4) for a,b in
                            [(k+skip,len(T)),(72,np.searchsorted(dates,"2024-01-01")*12),(np.searchsorted(dates,"2024-01-01")*12,len(T))]])
    for k,x in [("mom12",before(12)),("ema6",op/pd.Series(op).ewm(span=6,adjust=False).mean().to_numpy()-1)]:
        print(k,[corr(x[stamp.dt.year.between(a,b)],r[stamp.dt.year.between(a,b)]) for a,b in [(2020,2023),(2024,2026)]])
    def spectrum(x):
        powr=abs(np.fft.rfft(x-x.mean(axis=-1,keepdims=True),axis=-1)[...,1:])**2
        return powr/powr.mean(axis=-1,keepdims=True)
    p=spectrum(D)
    print("FFT peaks",[(round(N/(j+1),3),round(p[j],2)) for j in p.argsort()[::-1][:8]])
    rng=np.random.default_rng(910)
    peaks=[]; maxcorr=[]
    for _ in range(50):
        # Symmetric innovation null with original sequence of absolute moves.
        m=rng.choice([-1,1],size=(100,N))*D
        peaks.extend(spectrum(m).max(1))
        null=np.zeros(len(m))
        for k in range(1,31):
            a,b=m[:,k:],m[:,:-k]
            a=a-a.mean(1,keepdims=True)
            b=b-b.mean(1,keepdims=True)
            null=np.maximum(null,abs((a*b).sum(1))/np.sqrt((a*a).sum(1)*(b*b).sum(1)))
        maxcorr.extend(null)
    print("Max FFT null p",np.mean(np.array(peaks)>=p.max()),"familywise 30 lags p at 3,8,12",
          [np.mean(np.array(maxcorr)>=abs(acf(D,k))) for k in [3,8,12]])
    a = pd.DataFrame({"hour":stamp.dt.hour,"weekday":h.weekday,"month":stamp.dt.month,"dom":stamp.dt.day,"return":r})
    for g in ["hour","weekday","month","dom",["hour","weekday"]]:
        t=a.groupby(g)["return"].agg(["mean","std","size"])
        print(g, (abs(t["mean"])*np.sqrt(t["size"])/t["std"]).max().round(3))
    return p


if __name__ == "__main__":
    diagnose_news()
    cycles()
