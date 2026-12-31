"""Challenge 13 only. All decision features are aligned at the next 08:00 open."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
H = pd.read_csv(BASE / 'prices_hourly.csv', parse_dates=['timestamp'])
D = pd.read_csv(BASE / 'prices_daily.csv', parse_dates=['date'])
N = pd.read_csv(BASE / 'news.csv', parse_dates=['timestamp', 'tradable_from_bar'])
assert H.timestamp.is_monotonic_increasing and H.timestamp.is_unique
assert (H.timestamp.iloc[::12].dt.normalize().to_numpy() == D.date).all()
assert (H.close.iloc[11::12].to_numpy() == D.close).all()
assert (H.open.iloc[::12].to_numpy() == D.open).all()
assert (H.open.to_numpy()[1:] == H.close.to_numpy()[:-1]).all()
assert (N.timestamp <= N.tradable_from_bar).all()
N['when'] = N.tradable_from_bar.dt.normalize().map(dict(zip(D.date,D.index)))
N = N.dropna(subset=['when']).copy()
N['when'] = N.when.astype(int)
N['sign'] = np.where(N.sentiment=='positive',1,-1)
N['signed'] = N.strength*N.sign
N['tag'] = N.window.str[0] + N.sentiment.str[0]
# Never use the current day's intraday headlines in an opening decision.
N['available'] = N.when + (N.window=='intraday').astype(int)
assert (N.loc[N.available<len(D),'tradable_from_bar'].values <=
        H.timestamp.values[12*N.loc[N.available<len(D),'available']]).all()
E=N[N.category=='ENERGY_COSTS']
U=E.groupby(['available','tag']).strength.max().unstack().reindex(D.index).fillna(-1.)
names=['ap','pp','an','pn','ip','in']
U=U[names]
W=D.date.dt.weekday.to_numpy()
R=1e4*np.log(H.close/H.open).to_numpy().reshape(-1,12)
Y=R.sum(axis=1)
V=np.sqrt((R**2).sum(axis=1))
assert np.allclose(Y,1e4*np.log(D.close/D.open))
S=(U.ap>=.60).astype(int)+(U.pp>=.60).astype(int)-(U.an>=.60).astype(int)
P=np.array([-3,0,1,2])[S+1]*(W>=2)
T=np.where(W==1,np.where(U.ap<0,4,-1),0)
FOLDS=list(range(36,1397,170))

def metrics(p,start,delay=0,cost=.00025,hourly=None):
    """Whole lots, dollar costs, mark to market, forced settlement at the end."""
    p=np.asarray(p,dtype=int)
    lots=np.repeat(p,12) if p.ndim==1 else p.reshape(-1)
    lots=np.roll(lots,delay)
    lots[:max(1,delay)]=0  # first opportunity follows the first live close
    source=H if hourly is None else hourly
    b=source.iloc[12*start:12*start+len(lots)]
    op=b.open.to_numpy()
    close=b.close.to_numpy()
    turnover=np.abs(np.diff(lots,prepend=0))
    fees=cost*25*op*turnover
    fees[-1]+=cost*25*close[-1]*abs(lots[-1])
    pnl=lots*25*(close-op)-fees
    equity=np.r_[1e6,1e6+np.cumsum(pnl)]
    assert (abs(lots)*25*op*(1+cost)<=equity[:-1]).all()
    ret=pnl/equity[:-1]
    prior=np.r_[0,lots[:-1]]
    trades=np.sum((lots!=0)&(prior*lots<=0))
    closes=np.flatnonzero((prior!=0)&(prior*lots<=0))
    # Reassign the cost of exiting an old position on reversal to the closed trade.
    flow=np.cumsum(pnl)
    realized=flow[closes-1]-abs(prior[closes])*25*cost*op[closes]
    if lots[-1]:
        realized=np.r_[realized,flow[-1]]
    outcomes=np.diff(realized,prepend=0)
    assert len(outcomes)==trades and np.isclose(outcomes.sum(),pnl.sum())
    return dict(net_pct=pnl.sum()/1e4, trades=trades,
                win_pct=(outcomes>0).mean()*100 if trades else 0.,
                hourly_sr=ret.mean()/ret.std() if ret.std() else 0.,
                risk_scaled=ret.mean()/ret.std()*len(ret)**.5 if ret.std() else 0.,
                dd_pct=100*max(1-equity/np.maximum.accumulate(equity)),
                cost_usd=fees.sum())
