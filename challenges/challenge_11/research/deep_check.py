"""Challenge 11. Local history only. Run with the workspace Python interpreter."""
import math
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, wilcoxon, fisher_exact
from audit import d, h, n, p, ret, price, yr, COST, LOT_T, HERE
from backtest import history, replay

HERE = HERE / 'research'
N, BREAK, TEST = len(d), 1045, 1396
R = ret.reshape(N,12)
Y = R.sum(axis=1)
P = p.to_numpy()
CORE = P>=.60
LOW = (P>0)&(P<.55)
V = (R**2).mean(axis=1)
DATES = d.date
PR = price.tolist()
START = 1e6
V0 = 900.
SEGMENTS = {'all':(0,N), 'early':(0,BREAK), 'late':(BREAK,N),
            'middle':(1226,1396), 'last':(TEST,N)}
rng = np.random.default_rng(111566)
news = n.copy()
news['day'] = DATES.searchsorted(news.tradable_from_bar.dt.normalize())
news = news[news.day<N].copy()
news['side'] = np.where(news.sentiment=='positive',1,-1)
news['bucket'] = news.category+' '+news.sentiment+' '+news.window
strengths = news.pivot_table(index='day', columns='bucket', values='strength', aggfunc='max').reindex(range(N)).fillna(0.)
def has(key):
    return strengths[key].to_numpy()>0
thu = d.weekday.eq('Thu').to_numpy()
missing = ~has("TRADE_POLICY positive after_close")
macro = has("MACRO negative pre_open")
up = (d.close>d.open).astype(int).rolling(2).sum().shift(1).eq(2).to_numpy()
X = np.stack([np.ones(N),thu,thu&missing,macro,up,CORE],axis=1)
def forecast(v=V,span=8):
    return pd.Series(np.r_[V0,v[:-1]]).ewm(span=span,adjust=False).mean().to_numpy()
VW = forecast()
def regress():
    for lo,hi in [(0,BREAK),(BREAK,N)]:
        x,y = X[lo:hi],Y[lo:hi]
        b=np.linalg.lstsq(x,y,rcond=None)[0]
        e=y-x@b
        se=(np.linalg.inv(x.T@x).diagonal() * (e@e)/(len(e)-x.shape[1]))**.5
        print(lo,hi,'R2', round(1-e.var()/y.var(),5),'coefficients',b.round(2),'t', (b/se).round(2))
        print('predicted variance correlation',np.corrcoef(VW[lo:hi],V[lo:hi])[0,1].round(4),
              'volatility correlation',np.corrcoef(VW[lo:hi]**.5,V[lo:hi]**.5)[0,1].round(4))
    totals=[]
    for key in ['PRODUCTION positive pre_open','PRODUCTION negative pre_open',
                'PRODUCTION positive after_close','PRODUCTION positive intraday']:
        g=news[(news.bucket==key)&(news.strength>=.6)].groupby('day').size()
        totals.append([sum(g>1),sum(g==1)])
        print(key, 'at least .6', g.sum(),'headlines',len(g),'days',sum(g>1),'multi')
    print('descriptive repeat test vs other pre-open and after-close',fisher_exact(
          [totals[0],np.sum(totals[1:3],axis=0)], alternative='less'))
    print('non-clustered vs follow-on')
    prev=np.r_[False,CORE[:-1]]
    for mask in [~prev,prev]:
        days=np.flatnonzero(CORE&mask)
        print(len(days),len(days)/mask.sum(),Y[days-1].mean(),Y[days].mean())
    print('low headline long',LOW.sum(),Y[LOW].mean(),sum(Y[LOW]>0),ttest_1samp(Y[LOW],0),wilcoxon(Y[LOW]))
    print('prior to open variance, signal-day volatility and return',
          np.corrcoef(VW[BREAK:][CORE[BREAK:]]**.5,-Y[BREAK:][CORE[BREAK:]])[0,1])
    print('cutoff gap',list(zip(DATES[(P>=.55)&(P<.6)].dt.strftime('%Y-%m-%d'),P[(P>=.55)&(P<.6)],Y[(P>=.55)&(P<.6)].round(1))))


def sim(lo, hi, *, direction=None, scale=None, threshold=.60, weak=False, base=.20, cap=.25,
        lots=5, power=.75, span=8, carry=True, early=False, clips=False, delay=0, fee=COST,
        forecast_path=None, details=False):
    """Trade a pre-open schedule. First tick and final liquidation follow the supplied guide.
    clips=True limits every change to five lots per bar, representing serial execution delays."""
    if forecast_path is None:
        var=V0
        for k in range(max(0,lo-60),lo):
            var += 2/(span+1)*(V[k]-var)
    if direction is None:
        direction = -(P>=threshold).astype(int)
        if weak:
            direction[LOW]=1
    eq=START
    pos=0
    held=Counter()
    path=np.zeros((hi-lo,12))
    completed=0
    for j in range(lo,hi):
        if forecast_path is not None:
            var=forecast_path[j]
        side=int(direction[j])
        if not side and pos==0:
            var+=2/(span+1)*(V[j]-var)
            continue
        # At the session's first tick the 08:00 move has already occurred.
        level=PR[12*j] if j==lo else PR[12*j-1]
        units=eq/(level*LOT_T*(1+COST))
        weight=base*(V0/max(1,var))**power
        if scale is not None:
            weight*=scale[j]
        target=side*min(lots,math.floor(cap*units),round(weight*units))
        if target:
            held[abs(target)]+=1
        entry=(j==lo)+delay
        for hour in range(12):
            i=12*j+hour
            before=eq
            if i>12*lo:
                eq+=pos*LOT_T*(PR[i]-PR[i-1])
            # The new order is charged to the just-closed bar's equity.
            if hour==11 and (j==hi-1 or not carry):
                if pos:
                    completed+=1
                eq-=abs(pos)*fee*LOT_T*PR[i]
                pos=0
            if early and hour==10 and pos:
                completed+=1
                eq-=abs(pos)*fee*LOT_T*PR[i]
                pos=0
            path[j-lo,hour]=eq-before
            # Apply current day's remaining clips at this bar's open, retroactively
            # correcting P&L for this bar and booking costs at the preceding close.
            if hour>=entry and not (early and hour>=10) and hour<11 and pos!=target:
                delta=target-pos
                if clips:
                    delta=max(-5,min(5,delta))
                if pos and pos*(pos+delta)<=0:
                    completed+=1
                cost=abs(delta)*fee*LOT_T*PR[i-1]
                pnl=delta*LOT_T*(PR[i]-PR[i-1])
                path.flat[i-12*lo-1]-=cost
                path[j-lo,hour]+=pnl
                eq+=pnl-cost
                pos+=delta
        var+=2/(span+1)*(V[j]-var)
    path=path.ravel()
    hourly=path/(START+np.r_[0.,np.cumsum(path[:-1])])
    sr=hourly.mean()/hourly.std(ddof=1) if hourly.any() else 0.
    if details:
        return hourly.reshape(-1,12),held
    return eq/START-1, sr, completed


VARIANTS={
 'current':{}, 'constant':dict(power=0), 'volatility':dict(power=.5),
 'variance':dict(power=1), 'span 5':dict(span=5), 'span 20':dict(span=20),
 'threshold .55':dict(threshold=.55), 'threshold .50':dict(threshold=.50),
 'add weak long':dict(weak=True), 'weak only':dict(direction=LOW.astype(int)),
 'early close':dict(early=True), 'close daily':dict(carry=False),
 '60% ideal':dict(base=.60,cap=1.,lots=20),
 '60% staged':dict(base=.60,cap=1.,lots=20,clips=True),
 '60% cap15':dict(base=.60,cap=.85,lots=15,clips=True),
 'one bar late':dict(delay=1), 'double fee':dict(fee=.0005)}
def comparisons():
    bars,headlines=history()
    for lo,hi in SEGMENTS.values():
        ref=replay(bars,headlines,lo,hi)
        assert np.allclose(sim(lo,hi),[ref['ret'],ref['sharpe'],ref['count']],atol=1e-10,rtol=0)
    table=[]
    for label,kw in VARIANTS.items():
        row={'strategy':label}
        for block, (lo,hi) in SEGMENTS.items():
            gain,sr,count=sim(lo,hi,**kw)
            row[block]=sr
            if block=='late':
                row.update(net=gain,trades=count)
        table.append(row)
    print(pd.DataFrame(table).round(5).to_string(index=False))
    print('late sizes',sim(BREAK,N,details=True)[1])
    print('remove best 3 days, set hourly returns to zero')
    for lo in [BREAK,TEST]:
        hh,_=sim(lo,N,details=True)
        hh[np.argsort(np.prod(1+hh,axis=1))[-3:]]=0
        print(lo,hh.mean()/hh.std(ddof=1))
    roll=pd.DataFrame([sim(j,j+170) for j in range(N-169)],columns=['net','current','trades'])
    for label in ['add weak long','early close','60% staged','constant']:
        roll.loc[BREAK:,label]=[sim(j,j+170,**VARIANTS[label])[1] for j in range(BREAK,N-169)]
    print('all rolling trade counts',roll.trades.agg(['min','median','max']).to_dict())
    print(roll.loc[BREAK:].agg(['min','median','max']).round(5).to_string())
    print('nonoverlap 170-day starts from last day backwards')
    print(roll.iloc[::-170].round(4).to_string())
    roll['end']=DATES.iloc[169:].to_numpy()
    roll.to_csv(HERE/'rolling_check.csv',index=False)
    print('paired 10-day blocks, 95% SR difference intervals vs baseline')
    paths=np.stack([sim(BREAK,N,details=True,**kw)[0] for kw in VARIANTS.values()])
    size=N-BREAK
    sample=(rng.integers(size,size=(4000,math.ceil(size/10),1))+np.arange(10)).reshape(4000,-1)[:,:size]%size
    for j,hh in enumerate(paths):
        mu=hh.mean(1)[sample].mean(1)
        sd=np.sqrt(((hh**2).mean(1)[sample].mean(1)-mu**2)*(size*12)/(size*12-1))
        if j==0:
            ref=mu/sd
        else:
            print(list(VARIANTS)[j],np.quantile(mu/sd-ref,[.025,.975]).round(5))


if __name__=='__main__':
    regress()
    comparisons()
