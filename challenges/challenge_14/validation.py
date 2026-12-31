"""Exact whole-lot rolling sessions. All feature values use information available at bar open."""
import numpy as np
import pandas as pd
import audit as au
from backtest import BARS, START, Strategy, simulate
from strategy import FEE_BP, TONNES, MAX_LOTS

def bb_signal(length=48, band=2., exit_mean=True, ddof=0):
    p=pd.Series(au.P)
    roll=p.rolling(length)
    z=((p-roll.mean())/roll.std(ddof=ddof)).fillna(0).to_numpy()
    signal=np.zeros(len(p),dtype=int)
    for i,s in enumerate(z):
        if abs(s)>=band:
            signal[i]=int(np.sign(s))
        elif exit_mean and s*signal[i-1]>0:
            signal[i]=signal[i-1]
    return signal


def clip_targets(want):
    result=np.zeros(len(want),dtype=int)
    held=0
    for i,v in enumerate(want):
        held=min(MAX_LOTS,held+5,max(-MAX_LOTS,held-5,int(v)))
        result[i]=held
    return result


def path(positions,first,last):
    """Trade one interval, including the last liquidation. Count closed directions."""
    price,close=au.P[first:last],au.C[first:last]
    change=np.diff(positions,prepend=0)
    assert np.max(abs(change))<=5 and np.max(abs(positions))<=MAX_LOTS
    fee=price*TONNES*FEE_BP/10000
    delta=positions*(close-price)*TONNES-abs(change)*fee
    delta[-1]-=abs(positions[-1])*close[-1]*TONNES*FEE_BP/10000
    nav=START+np.r_[0,np.cumsum(delta)]
    assert (abs(positions)*price*TONNES*1.00025<nav[:-1]).all()
    returns=delta/nav[:-1]
    # Charge the closing part of a reversal to the outgoing trade.
    old=positions-change
    entries=np.flatnonzero((positions!=0)&(positions*old<=0))
    entry_nav=nav[entries]-abs(old[entries])*fee[entries]
    trade_pnl=np.diff(np.r_[entry_nav,nav[-1]])
    assert abs(trade_pnl.sum()-delta.sum())<1e-5
    return dict(ret=100*(nav[-1]/START-1),trades=len(entries),hit=100*np.mean(trade_pnl>0) if len(entries) else 0.,
                sr=returns.mean()/(returns.std() or 1.),dd=100*np.max(1-nav/np.maximum.accumulate(nav)),
                orders=np.count_nonzero(change))


def live_series(**params):
    """Compute normal positions and the corrected first day of each potential start."""
    def get_day(idx,held,skip):
        s=Strategy(**params)
        out=[]
        for j,(bar,wd,price,_,news,var) in enumerate(au.ROWS[idx:idx+12]):
            q=s.target(bar,wd,news,var,price,held)
            held=0 if skip and j==0 else q
            out.append(held)
        return out
    normal,firsts=[],[]
    for k in range(0,len(au.ROWS),12):
        seq=get_day(k,normal[-1] if normal else 0,False)
        normal.extend(seq)
        firsts.append(get_day(k,0,True))
    def take(first,last):
        result=np.array(normal[first:last])
        result[:12]=firsts[first//12]
        i=12
        while i<len(result) and result[i-1]!=normal[first+i-1]:
            result[i:i+12]=get_day(first+i,result[i-1],False)
            i+=12
        return result
    return take


def fixed_series(raw):
    def take(first,last):
        x=raw[first:last].copy()
        x[0]=0
        return clip_targets(x)
    return take


def common():
    drift=(~au.G & (au.hour>=9)).astype(int)
    macro=au.M.astype(int)
    tue=np.where(au.T,np.where(au.G,-1,3),0)
    lag=au.shift(au.R)
    momentum=np.sign(lag)*(abs(lag)>50)
    constant=tue+2*macro
    sample_bb=bb_signal(exit_mean=False,ddof=1)
    return {'BB48 sample':sample_bb, 'Fixed + BB48 sample':constant+sample_bb, 'All-day absence 09':drift,'Macro':macro,'Pasted equal':np.maximum(drift,macro),
            'Pasted 1 to 3':np.maximum(drift,3*macro),'Tuesday 3/-1':tue,
            'Tuesday + macro fixed':constant,'Lag >50':momentum,
            'BB48 outside':bb_signal(exit_mean=False),'BB48 to mean':bb_signal(),
            'Fixed + lag >50':constant+momentum,'Fixed + BB48':constant+bb_signal()}


def rolling():
    rules={key:fixed_series(x) for key,x in common().items()}
    rules['Live']=live_series()
    rules['Live + inventory']=live_series(inventory_bp=-12)
    rules['Dynamic Tuesday']=live_series(macro_bp=0)
    rules['Dynamic macro']=live_series(tuesdays=False)
    results=[]
    for name,fn in rules.items():
        for k in range(2*12,len(au.R)-BARS+1,60): # Tuesday starts, identical weekday to live
            q=fn(k,k+BARS)
            row=path(q,k,k+BARS)
            if name=='Live' and k in (24,24+60*120,len(au.R)-BARS,len(au.R)-2*BARS):
                exact=simulate(au.ROWS[k:k+BARS],Strategy())
                np.testing.assert_allclose([row[a] for a in ('ret','trades','hit','sr','dd','orders')],
                                           [*exact[:4],*exact[5:]],atol=1e-8)
            results.append(dict(rule=name,start=au.D.date[k//12],end=au.D.date[k//12+169],**row))
    out=pd.DataFrame(results)
    out.to_csv(au.ROOT/'rolling.csv',index=False,float_format='%.7g')
    for title,subset in [('All',out),('2024 onward',out[out.start.dt.year>=2024])]:
        print(title)
        print(subset.groupby('rule').agg(median_ret=('ret','median'),median_sr=('sr','median'),
                  p10=('sr',lambda x:x.quantile(.1)),p90=('sr',lambda x:x.quantile(.9)),
                  positive=('sr',lambda x: 100*(x>0).mean()),minimum_trades=('trades','min')).round(4).to_string())
    return out


def sizing():
    """Integer sensitivity grid, without selecting a winner on the same data."""
    rows=[]
    for g in [1,2,3,4,5]:
        for m in [1,2,3,4,5]:
            for short in [0,1,2]:
                raw=au.T*np.where(au.G,-short,g) + m*au.M
                for start,end in [(2020,2023),(2024,2025),(2026,2026)]:
                    which=np.flatnonzero((au.year>=start)&(au.year<=end))
                    lo,hi=which[0],which[-1]+1
                    r=path(fixed_series(raw)(lo,hi),lo,hi)
                    rows.append(dict(tuesday_long=g,tuesday_short=short,macro=m,period=start,**r))
    frame=pd.DataFrame(rows)
    frame.to_csv(au.ROOT/'sizing.csv',index=False)
    print('Sizing quartiles',frame.groupby('period').sr.quantile([0,.25,.5,.75,1]).unstack().round(4))
    return frame


def price_results():
    out=[]
    candidates=common()
    for name in candidates:
        for start,end in [(2020,2023),(2024,2025),(2026,2026),(2024,2026)]:
            idx=np.flatnonzero((au.year>=start)&(au.year<=end))
            lo,hi=idx[0],idx[-1]+1
            pos=fixed_series(candidates[name])(lo,hi)
            gross=pos*(au.C[idx]-au.P[idx])*25
            r=path(pos,lo,hi)
            out.append(dict(rule=name,start=start,end=end,gross_sr=gross.mean()/gross.std(),**r))
    res=pd.DataFrame(out)
    print(res[res.start>=2024].round(4).to_string(index=False))
    res.to_csv(au.ROOT/'comparisons.csv',index=False)


if __name__=='__main__':
    sizing()
    price_results()
    rolling()
