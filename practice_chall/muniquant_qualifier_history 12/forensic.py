"""Challenge 12. Checks of the supplied drift, change point and filter claims."""
import numpy as np
from scipy.stats import chi2, ttest_1samp, ttest_ind, pearsonr
from robustness import (N, op, cl, lr, tu, we, production, supply, risk, realized, analyst, year, d,
                        factor, y, recent, sharpe, resample, lot_path, coefficient, weekday_effect)
from critique import exact_pnl
from shadow import HiddenRegime, alternatives, replay, metrics
from my_bot import history, HOUR_SIGMA


def grid_forecast(x,observed):
    from my_bot import warmup
    model=HiddenRegime()
    warmup(model)
    grid=np.array(model.grid)
    w=np.tile(model.weights,(len(x),1))
    estimates=np.empty_like(x)
    for j in range(x.shape[1]):
        estimates[:,j]=(w*grid).sum(axis=1)
        w=(w*(1-model.switch)+model.switch/len(grid))*np.exp(-.5*((observed[:,j,None]-x[:,j,None]*grid)/model.sigma)**2)
        w/=w.sum(axis=1,keepdims=True)
    return estimates


def model_check():
    bars=list(history())
    masks=[year>0,(year>=2020)&(year<2025),year==2025,year==2026,recent,np.arange(N)>=N-170]
    p={}
    print('Full 2020-24 2025 2026 recent last170 | return, trades, win%, SR, DD | final slope')
    for name,(m,clips) in alternatives().items():
        pos=replay(m,bars,clips=clips)
        z=np.array(pos).reshape(N,12)
        p[name]=z
        print(name,np.round([sharpe(exact_pnl(z,k)) for k in masks],5),
              np.round(metrics(bars,pos),5),round(m.beta,3))
    for baseline in ['Original','Deployed two orders','60 no scaling']:
        for mask in [masks[0],year>=2024,recent]:
            lhs=exact_pnl(p['HMM two orders'],mask)
            rhs=exact_pnl(p[baseline],mask)
            diff=resample(lhs)-resample(rhs)
            print('HMM vs',baseline,mask.sum(),np.round([sharpe(lhs)-sharpe(rhs),*np.quantile(diff,[.025,.975])],5))
    for turn in [.001,.003,.005,.01,.02]:
        for lo,hi,sd in [(-60,90,108),(-90,90,108),(-120,120,108),(-60,90,85),(-60,90,135)]:
            m=HiddenRegime(switch=turn,low=lo,high=hi,sigma=sd)
            z=np.array(replay(m,bars,clips=2)).reshape(N,12)
            print('sensitivity',turn,lo,hi,sd,np.round([sharpe(exact_pnl(z,k)) for k in masks],5),round(m.beta,2))


def structure():
    v=lr.sum(axis=1)
    prod=(year>=2020)&(year<2025)&production
    early=(year>=2020)&(year<2025)
    for a,b in [(tu&supply,tu&~supply),(prod,early&~production)]:
        obs=lr[a].mean(axis=0)-lr[b].mean(axis=0)
        cov=np.cov(lr[a].T)/a.sum()+np.cov(lr[b].T)/b.sum()
        print('WLS',a.sum(),b.sum(),'spread',obs.round(2))
        for weight in [np.diag(1/cov.diagonal()),np.linalg.inv(cov)]:
            sigma=lr.std(axis=0)
            for power in [0,1,2]:
                x=sigma**power
                residual=obs-(x@weight@obs)/(x@weight@x)*x
                stat=residual@weight@residual
                print(power,round(stat,3),round(chi2.sf(stat,11),4))
    for name,g in [('Tue-',tu&~supply),('Tue+',tu&supply),('Wed-',we&(analyst==20)),('Prod+',prod)]:
        raw=lr[g]
        corr=pearsonr(raw[:,:6].sum(axis=1),raw[:,6:].sum(axis=1))
        low=g&(risk<=np.median(risk))
        high=g&~low
        print(name,'AM/PM r, CI, vol split n, mean, sd, Welch p',
              np.round([corr.statistic,*corr.confidence_interval(),low.sum(),v[low].mean(),v[low].std(ddof=1),
                        high.sum(),v[high].mean(),v[high].std(ddof=1),ttest_ind(v[low],v[high],equal_var=False).pvalue],4))
    print('RV lag correlations',[round(pearsonr(realized[:-k],realized[k:]).statistic,4) for k in [1,5,10,20]])
    for g in [analyst==20,(analyst>=9)&(analyst<18),analyst==18,analyst==19]:
        for sub in [year>0,year==2026]:
            close=lr[we&g&sub,-1]
            t=ttest_1samp(close,0)
            print('Wed last',len(close),np.round([close.mean(),t.statistic,*t.confidence_interval()],2))
    for sub in [year>0,year==2026]:
        k=we&(analyst<18)&sub
        # Test extra shock vs average remaining eligible hours on the same days.
        other=(lr[k,:-1]*(np.arange(8,19)>=analyst[k,None])).sum(axis=1)/(19-analyst[k])
        diff=lr[k,-1]-other
        t=ttest_1samp(diff,0)
        print('Wed last minus earlier eligible mean',len(diff),np.round([diff.mean(),t.statistic,t.pvalue,*t.confidence_interval()],4))


def breaks():
    # Through-zero model of the same adjusted returns, two changes at most.
    xx,xy,yy=[np.r_[0,np.cumsum(z)] for z in (factor**2,factor*y,y*y)]
    def slope(i,j):
        return (xy[j]-xy[i])/(xx[j]-xx[i])
    def error(i,j):
        return yy[j]-yy[i]-slope(i,j)*(xy[j]-xy[i])
    for L in (125,250,350):
        start=np.arange(L,N-L+1)
        err=error(0,start)+error(start,N)
        i=start[err.argmin()]
        print('one break',L,d.index[i],slope(0,i),slope(i,N))
        scores=[]
        for j in range(2*L,N-L+1):
            cand=np.arange(L,j-L+1)
            ss=error(0,cand)+error(cand,j)+error(j,N)
            scores.append((ss.min(),cand[ss.argmin()],j))
        err2,i,j=min(scores)
        print('two breaks',L,d.index[i],d.index[j],np.round([slope(0,i),slope(i,j),slope(j,N)],2))


if __name__=='__main__':
    structure()
    breaks()
    model_check()
