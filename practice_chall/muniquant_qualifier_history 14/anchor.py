"""Check price anchoring against matched paths, rebuilding causal rules on every path."""
import numpy as np
import pandas as pd
from audit import D, ROOT, R, C, P, H, T, G, M, I, year, shift
from variants import Case, policy, run, ou, L, BARS, STARTS, MULT

logclose=np.log(D.close.values)
dlog=np.diff(logclose)
lookbacks=(120,180,250,320,500)
bands=(1.,1.5,2.)


def regression(x):
    delta=np.diff(x,axis=-1)
    prev=x[...,:-1]
    centered=prev-prev.mean(-1,keepdims=True)
    xx=(centered**2).sum(-1)
    slope=(centered*delta).sum(-1)/xx
    error=delta-delta.mean(-1,keepdims=True)-slope[...,None]*centered
    t=slope*np.sqrt(xx*(delta.shape[-1]-2)/(error**2).sum(-1))
    return t,slope,np.exp(prev.mean(-1)-delta.mean(-1)/slope)


def conditional(x,window):
    """Z of today's close using data through today, to trade the following day."""
    p=np.pad(np.cumsum(x,axis=1),((0,0),(1,0)))
    p2=np.pad(np.cumsum(x*x,axis=1),((0,0),(1,0)))
    m=(p[:,window:]-p[:,:-window])/window
    var=(p2[:,window:]-p2[:,:-window])/window-m*m
    return (x[:,window-1:]-m)/np.sqrt(var.clip(1.e-12)*window/(window-1))


def replay_null(x):
    """Friction-adjusted daily log bp per unit exposure. No trading before warm-up.
    Recompute opening, holding and exit dates rather than reusing observed positions.
    """
    scores=[]
    for window in lookbacks:
        z=conditional(x[:,:-1],window)
        # Most recent crossing of either threshold vs most recent crossing of zero.
        # The current sign identifies the side. Reset positions at the mean.
        idx=np.arange(1,z.shape[1]+1)
        crossed=np.pad(np.sign(z[:,1:])!=np.sign(z[:,:-1]),((0,0),(1,0)))
        reset=np.maximum.accumulate(crossed*idx,axis=1)
        moves=np.diff(x[:,window-1:],axis=1)*1e4
        for band in bands:
            trigger=np.maximum.accumulate((abs(z)>band)*idx,axis=1)
            q=-np.sign(z)*((trigger>0)&(trigger>=reset))
            bp=moves*q-2.5*abs(np.diff(q,prepend=0,axis=1))
            bp[:,-1]-=2.5*abs(q[:,-1])
            scores.append(bp.sum(1)/np.linalg.norm(bp,axis=1).clip(1e-10))
    return np.column_stack(scores)


def walk(n=5000):
    obs=regression(logclose)[0]
    observed_range=np.exp(np.ptp(logclose))
    actual=replay_null(logclose[None,:])[0]
    for era in [(2020,2023),(2024,2026),(2019,2026)]:
        which=(D.date.dt.year>=era[0])&(D.date.dt.year<=era[1])
        t,b,e=regression(logclose[which])
        print(era,'DF %.3f anchor %.1f speed 252 %.2f simplified correction %.2f'%(
            t,e,-b*252,(-b-4/(which.sum()-1))*252))
    print('Price range daily',D.close.min(),D.close.max(),observed_range,'hourly',C.min(),C.max(),C.max()/C.min())
    rows=[]
    for block in (1,5,20):
        rng=np.random.default_rng(1014+block)
        tests=[]
        for start in range(0,n,100):
            count=min(100,n-start)
            signs=rng.choice([-1.,1.],(count,int(np.ceil(len(dlog)/block))))
            increments=dlog*np.repeat(signs,block,axis=1)[:,:len(dlog)]
            x=np.pad(np.cumsum(increments,axis=1),((0,0),(1,0)))
            tests.append(np.column_stack([np.exp(np.ptp(x,axis=1)),regression(x)[0],replay_null(x)]))
        draws=np.vstack(tests)
        prob=lambda cond: (1+np.count_nonzero(cond))/(n+1)
        compact=draws[:,0]<=observed_range
        low=draws[:,1]<=obs
        print('block',block,'median range, median DF, p range, p DF, joint frequency',
              np.round([*np.median(draws[:,:2],axis=0),prob(compact),prob(low),prob(compact&low)],4))
        top=draws[:,2:].max(1)
        for j,(win,band) in enumerate((a,b) for a in lookbacks for b in bands):
            vals=(block,win,band,actual[j],prob(draws[:,j+2]>=actual[j]),prob(top>=actual[j]))
            rows.append(vals)
            if band==1.5:
                print('  window %d score %.2f p %.4f max adjusted %.4f'%(win,*vals[3:]))
    pd.DataFrame(rows,columns=['block','lookback','band','score','p_single','p_grid']).to_csv(
        ROOT/'anchor_null.csv',index=False)


def rolling():
    b=Case(13,True,36,True,2)
    base=Case()
    summaries=[]
    for label,case,extra in [('actual',base,None),('cap5 OU250',base,ou(250)),
                             ('DP36',b,None),('DP36 OU250',b,ou(250)),('DP36 OU500',b,ou(500))]:
        pol=policy(case)
        for start in range(STARTS[0],L-BARS+1,60):
            stats=run(pol,case,start,start+BARS,extra=extra)
            summaries.append(dict(name=label,day=start//12,start=D.date[start//12],disjoint=start in STARTS,**stats))
    z=pd.DataFrame(summaries)
    z.to_csv(ROOT/'anchor_windows.csv',index=False)
    print(z[z.disjoint].groupby('name').sr170.agg(['mean','min','median','last']).round(4))
    print(z.groupby('name').sr170.agg(['mean','min','median',lambda x:x.quantile(.1),lambda x:(x<0).sum()]).round(4))
    w=z[z.disjoint].pivot(index='day',columns='name',values='sr170')
    print(w.round(3).to_string())
    for name,parent in [('cap5 OU250','actual'),('DP36 OU250','DP36'),('DP36 OU500','DP36')]:
        diff=(w[name]-w[parent]).to_numpy()
        # Exact pairwise signs across the ten separate sessions. Sign symmetry is an assumption.
        signs=2*((np.arange(1024)[:,None] >> np.arange(10))&1)-1
        print(name,'wins',sum(diff>1.e-9),'ties',sum(abs(diff)<1.e-9),'mean lift',round(diff.mean(),4),
              'paired sign permutation p',round(np.mean(abs(signs@diff)>=abs(diff.sum())-1e-9),4))
    print('Last-day log price and position')
    for win in [250,500]:
        q=ou(win)[::12]
        print(win,'z',round(conditional(logclose[None,:],win)[0,-1],3),'last pos',q[-1],
              'entries',sum((q!=0)&(q!=shift(q))),'holding days',sum(q!=0))


if __name__=='__main__':
    walk()
    rolling()
