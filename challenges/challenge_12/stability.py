"""Check structural breaks and a rule-selection pipeline with fixed forward cutoffs."""
import numpy as np
import pandas as pd
from search import (ROOT,N,d,train,valid,recent,year,lr,production,tu,we,supply,analyst,
                    samples,op,cl,rv,volume,dow,strip_known)
from robustness import (resample,coefficient,lot_path,pnl,limit,sharpe,weekday_effect,risk_models)


def split_test(x, y, min_obs=200, reps=4999):
    """Supremum of score bridge, with 10-day block wild bootstrap under stability."""
    x=x-x.mean()
    y=y-y.mean()
    total=(x*x).sum()
    fraction=(x*x).cumsum()/total
    slope=x@y/total
    score=x*(y-x*slope)
    denom=np.sqrt((score*score).sum())
    cut=np.arange(min_obs,len(x)-min_obs+1)
    def bridge(a):
        v=np.cumsum(a,axis=-1)
        return (v[...,cut-1]-v[...,[-1]]*fraction[cut-1])/denom
    obs=bridge(score)
    i=np.abs(obs).argmax()
    j=cut[i]
    rng=np.random.default_rng(123)
    counts=0
    for k in range(0,reps,100):
        signs=rng.choice([-1.,1.],size=(min(reps-k,100),(len(x)+9)//10)).repeat(10,axis=1)[:,:len(x)]
        null=np.abs(bridge(signs*score)).max(axis=1)
        counts+=np.count_nonzero(null>=abs(obs[i]))
    return j,(counts+1)/(reps+1),cut,obs


def regimes():
    day=lr.sum(axis=1)
    for label, x, y in [
        ('Production',production.astype(float),day-weekday_effect),
        ('Tuesday',(tu*(supply.astype(float)-.8)),day),
        ('Wednesday',(we*((analyst<20).astype(float)-.8)),day)]:
        j,p,*_=split_test(x,y)
        print(label,'largest change at',d.index[j].date(),'search-adjusted p',p)
    # Partial out the weekday means for the single indicator only; apply same test to recent data.
    mask=recent
    j,p,*_=split_test(production[mask].astype(float),(day-weekday_effect)[mask],min_obs=90)
    print('Production 2025-26 only',d.index[mask][j].date(),'exploratory p',p)
    # Model comparison for variance. Day t input is known at t's opening.
    v,forecast=risk_models()
    for mask in [valid,recent,year==2026]:
        mse=lambda key:(rv[mask]-forecast[key][mask])**2
        base,aug=mse('prices'),mse('volume4')
        rng=np.random.default_rng(42)
        starts=rng.integers(len(base),size=(6000,(len(base)+9)//10))
        ids=((starts[:,:,None]+np.arange(10))%len(base)).reshape(6000,-1)[:,:len(base)]
        dist=1-aug[ids].mean(axis=1)/base[ids].mean(axis=1)
        print('Smoothed volume vs price MSE reduction',mask.sum(),round(100*(1-aug.mean()/base.mean()),2),
              '95% interval',np.round(np.quantile(dist,[.025,.975])*100,2))
        q=np.quantile(v[train],[.2,.8])
        print('Low/high prior volume mean variance',*(round(rv[g&mask].mean(),3) for g in [v<q[0],v>q[1]]))


def attribution():
    from robustness import y, factor
    print('Production factor slope with intercept, 10-day clustered approximate 95% range')
    for mask in [train,valid,year==2025,year==2026,recent]:
        x=factor[mask]
        residual=y[mask]
        b=np.polyfit(x,residual,1)[0]
        g=(x-x.mean())*(residual-residual.mean()-b*(x-x.mean()))
        blocks=np.add.reduceat(g,np.arange(0,len(g),10))
        se=np.linalg.norm(blocks)/np.sum((x-x.mean())**2)
        print(year[mask][0],year[mask][-1],np.round([b,b-1.96*se,b+1.96*se],2))
    for mask in [recent,year==2026]:
        path=limit(lot_path(coefficient()))
        gains=pnl(path,mask)
        sub=tu[mask]&~supply[mask]
        print('No-report Tuesdays, fraction of summed hourly returns',year[mask][0],
              sub.sum(),round(gains[sub].sum()/gains.sum(),3))


def walkforward():
    # The library and cutoffs are fixed by the 2020-23 period. At each new
    # year, fit the sign and rank on the prior years only. Keep the top rules
    # that paid their own costs in the fit period, then combine their votes.
    z=strip_known(lr)
    rules=list(samples())
    exposure=np.stack([x for _,x in rules])
    result=np.zeros((len(rules),N))
    profit=np.zeros_like(result)
    fees=np.zeros_like(result)
    for j,(_,a) in enumerate(rules):
        result[j]=(a*z).sum(axis=1)
        profit[j]=((cl-op)*a).sum(axis=1)
        fees[j]=.00025*((abs(np.diff(a,axis=1,prepend=0))*op).sum(axis=1)+abs(a[:,-1])*cl[:,-1])
    base=lot_path(coefficient())
    candidates=[1,10,50]
    overlay={k:np.zeros_like(lr) for k in candidates}
    for yr in [2024,2025,2026]:
        past=(year>=2020)&(year<yr)
        test=year==yr
        x=result[:,past]
        rank=x.sum(axis=1)/np.maximum(1,np.linalg.norm(x,axis=1))
        sign=np.sign(rank)
        allowed=profit[:,past].sum(axis=1)*sign > fees[:,past].sum(axis=1)
        order=np.argsort(-np.where(allowed,abs(rank),-1))
        print(yr,'top fit',rules[order[0]][0],sign[order[0]])
        for k in candidates:
            pick=order[:k]
            # Take one lot in the direction of a majority of active votes.
            votes=(exposure[pick][:,test,:]*sign[pick,None,None]).sum(axis=0)
            overlay[k][test]=np.sign(votes)
    for k in candidates:
        path=limit(np.clip(base+overlay[k],-5,5).astype(int))
        mask=year>=2024
        raw=pnl(path,mask)
        ref=pnl(limit(base),mask)
        diff=resample(raw)-resample(ref)
        print('Top',k,'standalone & augmented SR',round(sharpe(pnl(overlay[k],mask)),4),
              round(sharpe(raw),4),'change vs selected',round(sharpe(raw)-sharpe(ref),4),
              '95% range',np.round(np.quantile(diff,[.025,.975]),4))
        print('By year',*[round(sharpe(pnl(path,year==yr)),4) for yr in [2024,2025,2026]])


if __name__=='__main__':
    regimes()
    attribution()
    walkforward()
