"""Portfolio ablations, paired block uncertainty and a second risk forecast."""
import numpy as np
import pandas as pd
from backtest import replay, Strategy, history, metrics
from search import (ROOT,N,n,d,op,cl,year,hour,tu,we,analyst,supply,production,dow,
                    num,strength,lr,rv,volume,train,valid,recent,ema,lag,factor)
from my_bot import HOUR_SIGMA

# These responses are used only from the following open.
realized=((lr/np.asarray(HOUR_SIGMA))**2).mean(axis=1)
risk=lag(ema(np.r_[1.,realized],span=2/.22-1)[1:])
risk[0]=1.
weekday_effect=np.where(tu,np.where(supply,30,-120),
                        np.where(we,np.where(analyst==20,100,-25),0))
y=lr.sum(axis=1)-weekday_effect


def coefficient(length=250,half=120,ridge=3):
    kernel=.5**(np.arange(length)/half)
    xx=lag(np.convolve(factor**2,kernel)[:N])
    xy=lag(np.convolve(factor*y,kernel)[:N])
    beta=np.clip(xy/(xx+ridge),-90,90)
    beta[:60]=0
    return beta


def risk_models():
    # Parameters fixed on 2020-23, tested from 2024.
    q=volume.sum(axis=1)
    averages=np.array([q[train&(dow==k)].mean() for k in range(5)])
    normalized=q/averages[dow]
    v=lag(normalized)
    rv0=lag(ema(rv))
    ans={}
    for key,cols in [('prices',[rv0]),('volume',[rv0,v]),('volume4',[rv0,lag(ema(normalized,4))])]:
        X=np.column_stack([np.ones(N),*cols])
        fit=np.linalg.lstsq(X[train],rv[train],rcond=None)[0]
        ans[key]=np.clip(X@fit,.30,2.)
    return v,ans


def lot_path(beta, risk_input=risk, bps=23, delay=9, close_tilt=40, version='standard'):
    daily=beta*factor
    risk_mult=np.clip(.35+.65*risk_input,.65,1.50)[:,None]
    edge=daily+tu*np.where(supply,30,-120)
    target=np.sign(edge)*np.maximum(abs(edge)-5,0)
    remaining=np.maximum(1,20-analyst[:,None])
    quiet=.20/(.20+.80*(19-hour)/11)
    waiting=np.where(hour>=delay,np.maximum(0,daily[:,None]+np.minimum(60,100*quiet)-10),0)
    after=daily[:,None]-240/remaining-(hour==19)*close_tilt
    if version=='late_only':
        after=np.where(analyst[:,None]>=17,after,0)
    if version=='simple':
        after=np.broadcast_to(-40.,after.shape)
    if version=='no_wait':
        waiting=waiting*0
    scale=risk_mult*bps
    wed=np.where(analyst[:,None]<=hour,np.rint(after/scale),np.minimum(2,np.rint(waiting/scale)))
    goals=np.where(we[:,None],wed,np.rint(target[:,None]/scale))
    return np.clip(goals,-5,5).astype(int)


def limit(goals):
    a=goals.ravel().copy()
    # Consecutive goals are within +/-5; a large reversal takes two steps.
    for j in np.flatnonzero(abs(np.diff(a))>5)+1:
        a[j]=min(a[j-1]+5,max(a[j-1]-5,a[j]))
    if np.max(abs(np.diff(a)))>5:
        raise AssertionError('additional clip needed')
    return a.reshape(N,12)


def pnl(path,mask,cost=2.5):
    a=path[mask].ravel()
    price=op[mask].ravel()
    changes=abs(np.diff(a,prepend=0))
    pnl=25*(a*(cl[mask].ravel()-price)-price*changes*cost/1e4)
    pnl[-1]-=25*cost/1e4*cl[mask][-1,-1]*abs(a[-1])
    equity=1e6+np.r_[0,pnl.cumsum()]
    assert np.all(25*price*abs(a)<=equity[:-1]) and changes.max()<=5
    return (pnl/equity[:-1]).reshape(-1,12)


def sharpe(x):
    return x.mean()/x.std(ddof=1)


def resample(x, length=10, reps=6000):
    # Circular contiguous trading-day blocks. Use identical draws across strategies.
    m=len(x)
    rng=np.random.default_rng(12345)
    starts=rng.integers(m,size=(reps,(m+length-1)//length))
    ids=((starts[:,:,None]+np.arange(length))%m).reshape(reps,-1)[:,:m]
    first=x.mean(axis=1)[ids].mean(axis=1)
    second=(x*x).mean(axis=1)[ids].mean(axis=1)
    return first/np.sqrt((second-first**2)*x.size/(x.size-1))


def variants():
    beta=coefficient()
    _,forecasts=risk_models()
    core=lot_path(beta)
    eligible=analyst[:,None]<=hour
    z=lag((strength.ANA_int_n.values.reshape(N,12)-.5*num.ANA_int_n.values.reshape(N,12)).sum(axis=1))
    cool=lag(ema(rv))<.8
    top=-np.sign(z)*cool
    tilt=-np.sign(lr[:,:3].sum(axis=1))
    morning=(hour>=11)*tilt[:,None]
    late=(~we & (analyst>=17)&(analyst<20))[:,None]*(hour==19)
    return {name:limit(np.clip(path,-5,5).astype(int)) for name,path in {
        'Selected':core,'Weekdays':lot_path(np.zeros(N)), 'Tuesday only':lot_path(np.zeros(N))*tu[:,None],
        'No production on Mon Thu Fri':core*(tu|we)[:,None],
        'No variance scaling':lot_path(beta,np.ones(N)),
        'Price variance model':lot_path(beta,forecasts['prices']),
        'Volume variance model':lot_path(beta,forecasts['volume']),
        'Smoothed volume model':lot_path(beta,forecasts['volume4']),
        'Prior analyst tilt':core+top[:,None],
        'Morning reversal':core+morning,
        'Late analyst outside Wed':core-late.astype(int),
        'No Wednesday wait long':lot_path(beta,version='no_wait'),
        'Simple Wednesday short':lot_path(beta,version='simple'),
        'Only late Wednesday shorts':lot_path(beta,version='late_only'),
        'Wait from 14':lot_path(beta,delay=14),
        'No closing tilt':lot_path(beta,close_tilt=0),
        'Constant production +65':lot_path(np.full(N,65.)),
        'Constant production -40':lot_path(np.full(N,-40.)),
    }.items()}


def sensitivity():
    out=[]
    for length in (120,180,250,360):
        for half in (40,80,120,180,240):
            beta=coefficient(length,half)
            for bps in (18,23,28):
                path=limit(lot_path(beta,bps=bps))
                out.append([length,half,bps,*[sharpe(pnl(path,m)) for m in
                             [train,valid,recent,year==2025,year==2026,np.arange(N)>=N-170]]])
    return pd.DataFrame(out,columns=['days','half','bps','train','2024','recent','2025','2026','last170'])


def evaluate():
    paths=variants()
    selected=paths['Selected']
    data=list(history())
    assert np.array_equal(selected.ravel(), replay(Strategy(),data))
    assert np.array_equal(paths['Weekdays'].ravel(), replay(Strategy(production=False),data))
    print('Exact bot positions confirmed on all bars.')
    v,forecasts=risk_models()
    for period,m in [('Train',train),('2024',valid),('2025-26',recent),('2026',year==2026)]:
        print(period,'volume and next variance corr',round(np.corrcoef(v[m],rv[m])[0,1],3))
        for label,x in forecasts.items():
            print(label, 'MSE',round(((rv[m]-x[m])**2).mean(),4),
                  'corr',round(np.corrcoef(rv[m],x[m])[0,1],3))
    # Hold the training cut fixed for the volume model even in sensitivity checks.
    test=year>=2024
    out=[]
    ref=resample(pnl(selected,test))
    for name,path in paths.items():
        sr=[sharpe(pnl(path,m)) for m in [train,valid,recent,year==2025,year==2026,test]]
        delta=resample(pnl(path,test))-ref
        summary=metrics(data[-2040:],path.ravel()[-2040:])
        out.append([name,*sr,*np.quantile(delta,[.025,.975]),np.mean(delta>0),*summary])
    table=pd.DataFrame(out,columns=['name','train','2024','recent','2025','2026','2024-26','delta_lo','delta_hi',
                                    'win_share','last_ret','trades','hit','last_sr','last_dd']).set_index('name')
    print(table.drop(columns=['last_dd','hit','trades']).round(4).to_string())
    table.to_csv(ROOT/'ablation.csv',float_format='%.6f')
    grid=sensitivity()
    print('Spec sensitivity',grid.iloc[:,3:].quantile([0,.1,.5,.9,1]).round(4).to_string())
    grid.to_csv(ROOT/'sensitivity.csv',index=False,float_format='%.6f')
    for m in [test,recent,year==2026]:
        a=pnl(selected,m)
        b=pnl(paths['Weekdays'],m)
        print('Selected minus weekdays',m.sum(),round(sharpe(a)-sharpe(b),4))
        for length in [5,10,20]:
            lo,hi=np.quantile(resample(a,length)-resample(b,length),[.025,.975])
            print(length,'day blocks',round(lo,4),round(hi,4))
        print('SR interval',np.round(np.quantile(resample(a),[.025,.975]),4))
        for k in [1,5,10]:
            subset=np.argsort(a.sum(axis=1))[:-k]
            print('drop best',k,'days',round(sharpe(a[subset]),4))
        print('two times costs',round(sharpe(pnl(selected,m,5)),4))
        print('delay 1h',round(sharpe(pnl(np.roll(selected.ravel(),1).reshape(N,12),m)),4))


if __name__=='__main__':
    evaluate()
