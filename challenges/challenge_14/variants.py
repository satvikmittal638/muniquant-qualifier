"""Execution and sizing stress test. Runs offline and never imports the live client."""
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
from audit import C, P, R, H, D, L, T, G, M, VAR, ROOT
from strategy import HOUR_SD, RISK, FEE_BP, TONNES
from backtest import BARS, START
from validation import live_series

STARTS=np.arange(127*12,L-BARS+1,BARS)
MULT=np.sqrt(BARS)


@dataclass(frozen=True)
class Case:
    cap:int=5
    delay:bool=False
    half:int=36
    flat:bool=False
    clips:int=1
    overlap:str='normal'
    scaling:str='ewma'
    risk_ratio:float=1.


def variances(case):
    if case.scaling=='constant':
        return np.ones(len(D))
    if case.scaling=='inverse5':
        # Day-start volatility computed on the last five fully observed trading days.
        x=pd.Series(R).rolling(60).std().shift().fillna(39).values[::12]
        return np.clip(x/39,.45,3)
    if case.half==36:
        v=VAR[::12]
    else:
        z=np.minimum(25,(10000*np.log(C/P)/np.tile(HOUR_SD,len(D)))**2)
        v=pd.Series(np.r_[1,z]).ewm(halflife=case.half,adjust=False).mean().values[:-1:12]
    return np.clip(.9*v+.1,.45,3.)


def policy(case, *, scale_tuesday=False, risk_scale=None):
    # Bellman recursion over integer positions, conditional on day-start variance.
    # Macro can be acted on at this step. No later event is assumed in the recursion.
    cap=case.cap
    lots=np.arange(-cap,cap+1)
    base=np.where(T[::12],np.where(G[::12],-3.5,13.5),0.)
    scale=(variances(case) if risk_scale is None else risk_scale)*P[::12]/3000 * RISK*5/cap*case.risk_ratio
    allowed=min(5*case.clips,2*cap)
    trades=np.abs(lots[:,None]-lots[None,:])
    cost=np.where(trades<=allowed,FEE_BP*trades,1e8)
    # Same tie-break as strategy.py
    cost=cost+1e-11*trades+1e-13*abs(lots)[None,:]
    future=np.broadcast_to(-FEE_BP*abs(lots),(len(D),len(lots)))
    out=np.empty((len(D),12,len(lots)),dtype=np.int8)
    for j in reversed(range(12)):
        mu=np.where((base<0)&case.delay&(j==0),0.,base)
        if scale_tuesday:
            mu=mu*(HOUR_SD[j]/np.mean(HOUR_SD))
        sd=39. if case.flat else HOUR_SD[j]
        price=lambda x: x[:,None]*lots-(scale*(sd**2+x*x))[:,None]*lots**2
        state=price(mu)+future
        values=state[:,None,:]-cost[None,:,:]
        choice=values.argmax(axis=2)-cap
        pulse=M[j::12]
        actual=mu+13.5
        macro_state=price(actual)[pulse]+future[pulse]
        burst=(macro_state[:,None,:]-cost).argmax(axis=2)-cap
        if case.overlap=='ignore':
            burst[base[pulse]<0]=choice[pulse][base[pulse]<0]
        if case.overlap=='flat':
            burst[base[pulse]<0]=0
        choice[pulse]=burst
        # The live rule closes at once when no forecast remains.
        choice[(base==0)&~pulse]=0
        out[:,j]=choice
        future=values.max(axis=2)
    return out.reshape(L,-1)


def run(policy,case,start,stop,extra=None,record=False):
    held=0
    equity=START
    pos=np.zeros(stop-start,dtype=int)
    returns=np.zeros(stop-start)
    orders=capital=clipped=turnover=0
    for k,i in enumerate(range(start,stop)):
        q=int(policy[i,held+case.cap])
        if extra is not None:
            q+=int(extra[i])
        if not k:
            q=0
        maxpos=min(20,case.cap,int(.999*equity/(TONNES*P[i]*1.00025)))
        capital+=abs(q)>maxpos
        q=max(-maxpos,min(maxpos,q))
        # A fast 2-clip execution case and a frictionless 3-clip upper benchmark.
        # Three clips at every step would violate the five-actions-per-second rate.
        step_limit=case.clips*5
        clipped+=abs(q-held)>step_limit
        q=max(held-step_limit,min(held+step_limit,q))
        diff=abs(q-held)
        orders+=(diff+4)//5
        turnover+=diff
        pnl=TONNES*((C[i]-P[i])*q-FEE_BP*.0001*P[i]*diff)
        if i==stop-1:
            pnl-=TONNES*C[i]*FEE_BP*.0001*abs(q)
        returns[k]=pnl/equity
        equity+=pnl
        pos[k]=held=q
    if record:
        return returns,pos
    sr=returns.mean()/returns.std()
    direction=np.sign(pos)
    prev=np.r_[0,direction[:-1]]
    trades=int(((direction!=prev)&(direction!=0)).sum())
    change=abs(np.diff(pos,prepend=0))
    clips=(change+4)//5
    return dict(sr170=sr*MULT,ret=(equity/START-1)*100,trades=trades,orders=orders,
                multi=(clips>=2).sum(),three=(clips>=3).sum(),
                rate_excess=((clips[:-1]+clips[1:])>5).sum(),
                maxlots=max(abs(pos)),capital=capital,turnover=turnover)


def ou(days=250, threshold=1.5, exit_zero=True):
    p=np.log(D.close)
    z=((p-p.rolling(days).mean())/p.rolling(days).std()).shift().fillna(0)
    q=np.zeros(len(z),dtype=int)
    for i,x in enumerate(z):
        if abs(x)>threshold:
            q[i]=-np.sign(x)
        elif exit_zero and q[i-1]*x<0:
            q[i]=q[i-1]
    return np.repeat(q,12)


def cases():
    b=Case()
    alternative=Case(13,True,120,True,2)
    return {'actual':b,'skip 08 short':replace(b,delay=True),'120h':replace(b,half=120),
            'flat':replace(b,flat=True),'inverse vol 5d':replace(b,scaling='inverse5'),
            'no scaling':replace(b,scaling='constant'),'no macro reversal':replace(b,overlap='flat'),
            'ignore overlap':replace(b,overlap='ignore'),
            'combined 5':replace(alternative,cap=5,clips=1),
            '10 cap two clips':replace(alternative,cap=10),
            '13 cap one clip':replace(alternative,clips=1),
            '13 cap two clips':alternative,'13 cap ideal':replace(alternative,clips=3),
            '13 at original risk':replace(b,cap=13,risk_ratio=13/5,clips=2),
            '13 cap plus OU':alternative,'5 cap plus OU':b}


def block_stats(weekly):
    # Paired resampling on the disjoint paths, with 10-week blocks inside each resample.
    rng=np.random.default_rng(20261230)
    n=len(weekly['actual'])
    sample=(rng.integers(n,size=(5000,(n+9)//10,1))+np.arange(10)).reshape(5000,-1)[:,:n]%n
    def sr(x):
        mean=x.mean(1)[sample].mean(1)
        ms=(x**2).mean(1)[sample].mean(1)
        return MULT*mean/np.sqrt(ms-mean**2)
    base=sr(weekly['actual'])
    for label,arr in weekly.items():
        diff=sr(arr)-base
        print(label,'paired 95%',np.round(np.quantile(diff,[.025,.5,.975]),3))
    x=weekly['actual']
    null=rng.choice([-1,1],(9999,n))@x.sum(1)
    print('net weekly flips', (1+(abs(null)>=abs(x.sum())).sum())/10000,
          'full Sharpe',x.mean()/x.std())


def evaluate():
    history=[]
    weekly={}
    ref=live_series()
    for label,case in cases().items():
        pol=policy(case)
        extra=(ou()*(2 if case.cap>5 else 1)) if 'plus OU' in label else None
        seq=[]
        for j,start in enumerate(STARTS):
            raw,pos=run(pol,case,start,start+BARS,extra,record=True)
            if label=='actual':
                assert np.array_equal(pos,ref(start,start+BARS)),(j,np.flatnonzero(pos!=ref(start,start+BARS)))
            seq.append(raw)
            history.append(dict(variant=label,window=j+1,**run(pol,case,start,start+BARS,extra)))
        weekly[label]=np.concatenate(seq).reshape(-1,60)
    df=pd.DataFrame(history)
    scores=df.pivot(index='window',columns='variant',values='sr170')
    print(scores[['actual','skip 08 short','flat','120h','combined 5','13 cap two clips','13 cap plus OU']].round(3).to_string())
    summary=df.groupby('variant').agg(mean=('sr170','mean'),median=('sr170','median'),min=('sr170','min'),
                   meanRet=('ret','mean'),orders=('orders','mean'),multi=('multi','mean'),three=('three','mean'),
                   rate_excess=('rate_excess','sum'),turnover=('turnover','mean'))
    summary['wins']=(scores.subtract(scores.actual,axis=0)>1e-8).sum()
    print(summary.round(3).to_string())
    df.to_csv(ROOT/'variant_windows.csv',index=False)
    block_stats(weekly)


if __name__=='__main__':
    evaluate()
