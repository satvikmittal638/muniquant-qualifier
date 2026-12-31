"""Local sensitivity and multiple-comparison audit. Uses only this folder's CSVs."""
from pathlib import Path
from itertools import combinations, product
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from scipy.stats import norm
from backtest import dataset, simulate, BARS
from strategy import Strategy

ROOT = Path(__file__).resolve().parent
H = pd.read_csv(ROOT/'prices_hourly.csv', parse_dates=['timestamp'])
D = pd.read_csv(ROOT/'prices_daily.csv', parse_dates=['date'])
NEWS = pd.read_csv(ROOT/'news.csv', parse_dates=['tradable_from_bar','timestamp'])
N = NEWS[NEWS.tradable_from_bar <= H.timestamp.max()].copy()
N['i'] = H.timestamp.searchsorted(N.tradable_from_bar)
assert (H.timestamp.values[N.i] == N.tradable_from_bar.values).all()
L = len(H)
I = np.arange(L)
day, hour = I // 12, I % 12 + 8
year = H.timestamp.dt.year.values
weekday = H.timestamp.dt.weekday.values
P = H.open.to_numpy()
C = H.close.to_numpy()
R = 10000 * (C/P-1)
ROWS = dataset()
VAR = np.array([row[-1] for row in ROWS])
SD = np.sqrt(VAR) * np.tile([50,42,38,36,30,31,41,43,38,37,37,42],len(D))
WK = (day+4)//5  # Friday is the first day in this download
ANY = np.isin(I,N.i)


def flags(category, window='intraday', sentiment='positive'):
    sel = (N.category == category) & (N.window == window) & (N.sentiment == sentiment)
    return np.isin(I, N.i[sel])


def daily(x):
    return np.repeat(x.reshape(-1,12).any(axis=1),12)


G = daily(flags('GEOPOLITICS', 'after_close'))
A = daily(flags('GEOPOLITICS', 'after_close', 'negative'))
B = daily(flags('GEOPOLITICS', 'pre_open'))
J = flags('GEOPOLITICS')
J_SO_FAR = np.maximum.accumulate(J.reshape(-1,12),axis=1).ravel()
M, V = flags('MACRO'), flags('INVENTORIES')
T = weekday == 1
# Residuals for diagnostic tests only. Never pass these to the trading strategy.
inventory = np.maximum.reduce([np.roll(V,k) & (hour>=8+k) for k in range(3)])
BASE = T*np.where(G,-3.5,13.5) + 13.5*M - 14*inventory*(day < 1253)
Y = R - BASE


def shift(x,k=1):
    return pd.Series(x).shift(k).fillna(0).to_numpy()


def forward(x,k):
    return pd.Series(x).rolling(k).sum().shift(1-k).fillna(0).to_numpy()


def stat(x):
    return x.sum()/max(np.linalg.norm(x),1e-12)


def edge(x):
    return np.mean(x),np.mean(x) / np.std(x,ddof=1) * np.sqrt(len(x))


def by_week(x):
    return np.bincount(WK,weights=x)


class Family:
    """Two-sided max statistic under shared Rademacher signs on calendar weeks."""
    def __init__(self):
        self.names, self.values = [], []

    def add(self, name, pnl):
        w = by_week(pnl)
        if np.count_nonzero(w) >= 20:
            self.names.append(name)
            self.values.append(w)

    def test(self, name, permutations=4999):
        x = np.array(self.values)
        x /= np.linalg.norm(x,axis=1,keepdims=True)
        t = x.sum(1)
        rng = np.random.default_rng(14007)
        signs = rng.choice([-1.,1.], (permutations, x.shape[1]))
        maxima = np.zeros(permutations)
        for chunk in range(0,len(t),256):
            maxima = np.maximum(maxima,np.abs(signs @ x[chunk:chunk+256].T).max(axis=1))
        p = (1+permutations-np.searchsorted(np.sort(maxima),abs(t)))/(permutations+1)
        out = pd.DataFrame({'test': self.names,'weekly_stat': t,'family_p': p})
        out = out.iloc[np.argsort(-abs(t))]
        out.to_csv(ROOT/(name+'.csv'), index=False, float_format='%.6g')
        print(name, len(t),'tests, 95% max threshold',round(np.quantile(maxima,.95),2))
        print(out.head(8).round(4).to_string(index=False))
        return out


def scan_news():
    fam=Family()
    for (category,window,sentiment),z in N.groupby(['category','window','sentiment']):
        pulse=np.isin(I,z.i)
        mark=f'{category} {window} {sentiment}'
        for dow in [-1,0,1,2,3,4]:
            ok = (weekday==dow) if dow>=0 else np.ones(L,bool)
            for length in [1,2,3,6,12]:
                # Test the directional mean on all event bars.
                fam.add(f'{mark} wd={dow} horizon={length}',pulse*ok*forward(R,length))
            if window!='intraday':
                # Same-day difference in means, weighted to cancel weekday drift.
                mask = (hour==8)&ok
                for start in [8,9,14]:
                    mm=ok&(hour>=start)
                    contrast=(daily(pulse).astype(float)-pulse[mask].mean())*mm
                    fam.add(f'{mark} wd={dow} contrast {start}-close',contrast*R)
    return fam.test('news_tests')


def split_test(series,dates,label, min_size, reps=4999):
    """Max over all admissible single breaks. Signs flip entire week blocks under a constant mean."""
    dates=pd.DatetimeIndex(dates)
    week=(dates-dates[0].normalize()).days.to_numpy()//7
    x=series-np.mean(series)
    starts=np.flatnonzero(np.diff(week))+1
    wk=np.add.reduceat(x,np.r_[0,starts])
    where=(starts>=min_size)&(starts<=len(x)-min_size)
    starts=starts[where]
    # Pooled error normalization for the scan. Bootstrap keeps clusters and variable variance.
    f=starts/len(x)
    scale=np.sqrt(f*(1-f))*np.linalg.norm(x)
    def score(b):
        seq=(np.cumsum(b,axis=-1)[...,:-1][...,where]-np.sum(b,axis=-1,keepdims=True)*f)/scale
        return abs(seq)
    obs=score(wk)
    rng=np.random.default_rng(493)
    null=score(wk*rng.choice([-1,1],(reps,len(wk)))).max(1)
    j=starts[obs.argmax()]
    print(label,'best split', dates[j].date(), 'means', np.round([series[:j].mean(),series[j:].mean()],4),
          'stat',round(obs.max(),2),'scan p',round((1+sum(null>=obs.max()))/(reps+1),4))
    return dates[starts],obs,np.quantile(null,.95)


def changes():
    idx=np.flatnonzero(V)
    inv=forward(R,3)[idx]
    ad=split_test(inv,H.timestamp.iloc[idx],'inventory event 3h',75)
    idx=np.flatnonzero(M)
    split_test(R[idx],H.timestamp.iloc[idx],'macro event 1h',90)
    lag=shift(Y)
    xy=lag*Y/(SD*shift(SD).clip(20))
    ac=split_test(xy,H.timestamp,'scaled lag-1 product',260*12)
    split_test(lag*Y/40**2,H.timestamp,'raw residual lag-1 product',260*12)
    for k in range(2020,2027):
        s=year==k
        big=s&(abs(shift(R))>50)
        print(k, 'resid corr %.4f  lag>50 gross %.2f bp'%(
            np.corrcoef(Y[s],lag[s])[0,1],np.mean(np.sign(shift(R)[big])*R[big])))
    return ad,ac


def features():
    """All signals evaluated at the open, using only known news and closed bars."""
    prev=shift(R)
    sign=np.sign(prev)
    big=sign*(abs(prev)>50)
    prev_z=prev/shift(SD).clip(20)
    prev_news=shift(ANY.astype(int)).astype(bool)
    vol=H.volume_lots
    # Use expanding group means available as of the latest close.
    rel=shift((vol/vol.groupby([hour,ANY]).transform(lambda a:a.expanding(20).mean())).fillna(1))
    spread=shift(H.avg_spread_usd)
    body=shift((H.close-H.open)/(H.high-H.low).replace(0,np.nan))
    rng=shift(10000*(H.high-H.low)/H.open)/shift(SD).clip(20)
    wick=shift((2*H.close-H.high-H.low)/(H.high-H.low).replace(0,np.nan))
    yield 'signed body',body
    yield 'close location',wick
    yield 'lag1 magnitude',prev_z.clip(-3,3)
    yield 'distance 3000',np.log(P/3000)
    for bp in [0,20,30,40,50,60,75,100]:
        yield f'lag>{bp}',sign*(abs(prev)>bp)
    for k in [2,3,4,5,6,8,12,14,18,20,24,36,48,60,96,120,240,480]:
        win=H.open.rolling(k)
        bb=((H.open-win.mean())/win.std(ddof=0)).fillna(0).to_numpy()
        mom=(H.open.pct_change(k)*1e4/np.sqrt(k)/SD).fillna(0).to_numpy()
        rsi=(H.open.diff().ewm(alpha=1/k).mean()/H.open.diff().abs().ewm(alpha=1/k).mean()).fillna(0).to_numpy()
        yield f'RSI {k}', rsi
        yield f'momentum {k}',mom.clip(-3,3)
        yield f'BB {k}',bb
        yield f'high low {k}',(P>=win.max()).astype(float)-(P<=win.min()).astype(float)
        yield f'lag1 against trend {k}',big*(big*mom<0)
        yield f'lag1 follows trend {k}',big*(big*mom>0)
        for th in [1,1.5,2,2.5]:
            yield f'BB level {k} {th}',np.sign(bb)*(abs(bb)>=th)
            yield f'BB cross {k} {th}',np.sign(bb)*(abs(bb)>=th)*(abs(shift(bb))<th)
    for k in [2,3,4,5,6,9,12,15,24,36,48,60,120]:
        yield f'lag {k}', shift(R,k)/shift(SD,k).clip(20)
        yield f'streak {k}',sign*(abs(pd.Series(sign).rolling(k).sum().to_numpy())==k)
    subsets=dict(hiVol=rel>1.25,loVol=rel<.75,wide=spread>=2,narrow=spread<=1,
                 body=abs(body)>.7,range=rng>1.5,news=ANY,prevNews=prev_news,
                 geo=G,neg=A,pre=B,geoSoFar=J_SO_FAR,macro=M,inv=V,
                 priorUp=shift(R,2)>0,highVar=VAR>1.2,lowVar=VAR<.7)
    subsets.update({f'hour {k}':hour==k for k in range(8,20)})
    subsets.update({f'weekday {k}':weekday==k for k in range(5)})
    for name,mask in subsets.items():
        for lab,x in [('sign',sign),('large',big),('signed Z',prev_z.clip(-3,3))]:
            yield f'{name} {lab} yes',x*mask
            yield f'{name} {lab} no',x*~mask
    for k in (1,2,3,5,10,20,60):
        daily_ret=np.repeat(D.open.pct_change(k).fillna(0).values,12)
        yield f'daily sign {k}',np.sign(daily_ret)
        yield f'daily momentum {k}',daily_ret
    for (category,window,sentiment),z in N.groupby(['category','window','sentiment']):
        event=np.isin(I,z.i)
        label=f'{category} {window} {sentiment}'
        yield f'{label} strength',np.bincount(z.i,weights=z.strength-.5,minlength=L)
        yield f'{label} lag',event*sign
        yield f'{label} earlier',shift(event.astype(int))
        yield f'{label} after 2024',event.astype(int)


def scan_extra():
    fam=Family()
    times={'whole':year>=2020,'late':year>=2024}
    for name,x in features():
        for period,mask in times.items():
            for length in (1,3,6,12):
                fam.add(f'{period} {name} h={length}',x*mask*forward(Y,length))
    for combo in product([False,True],repeat=4):
        known=((G==combo[0])&(A==combo[1])&(B==combo[2])&(J_SO_FAR==combo[3]))
        for label,mask in [('morning',hour<14),('afternoon',hour>=14),('all',hour>=8)]:
            for dow in [-1,0,1,2,3,4]:
                ok=(weekday==dow) if dow>=0 else True
                fam.add(f'GEO {tuple(map(int,combo))} {label} wd={dow}',Y*known*ok*mask)
    return fam.test('feature_tests')


if __name__=='__main__':
    changes()
    scan_news()
    scan_extra()
