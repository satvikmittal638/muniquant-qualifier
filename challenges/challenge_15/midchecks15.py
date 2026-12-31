"""Mid-price and news interactions. Fixed specifications, prior cutoffs for tail tests."""
import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control,ttest_1samp
from threadpoolctl import threadpool_limits
from research15 import (ROOT,N,D,ix,Y,W,hr,d,h,o,c,r,n,move,roll,shift,pre,week,base,simulate,combined,fee,year,wd,month,days,later)
from interactions15 import forward,summary,short,eod,prev
from new_notes15 import ew
from robustness15 import moving,ci

def signals():
    lr=np.log1p(r)
    past=shift(lr)
    news=np.bincount(n.bar,np.where(n.sentiment=='positive',1.,-1.),minlength=N)[:N]
    def div(a,b):
        return a/np.where(b==0,np.nan,b)
    for k in [6,12,24,60,120]:
        path=roll(abs(past),k)
        x=roll(past,k)
        rms=np.sqrt(roll(past*past,k)/k)
        frac=roll((past>0)*1.,k)/k
        high=roll(o,k,'max')
        low=roll(o,k,'min')
        total=roll(news,k)
        yield f'efficiency {k}',div(abs(x),path)
        yield f'signed efficiency {k}',div(x,path)
        yield f'up fraction {k}',frac
        yield f'channel {k}',div(o-low,high-low)
        yield f'drawdown {k}',div(o,high)-1
        yield f'skew {k}',roll(past,k,'skew')
        yield f'kurtosis {k}',roll(past,k,'kurt')
        yield f'semivariance {k}',div(roll(past*abs(past),k),rms**2*k)
        yield f'acceleration {k}',x-shift(x,k)
        yield f'path divergence {k}',np.sign(frac-.5)*(np.sign(frac-.5)*x<0)
        yield f'news divergence {k}',np.sign(total)*(total*x<0)
        yield f'vol ratio {k}',div(rms,np.sqrt(roll(past**2,5*k)/(5*k)))
        yield f'variance ratio {k}',div(roll(x*x,5*k),k*roll(past*past,5*k))
    for label,key in [('WTD',(days+1)//5),('MTD',year*12+month)]:
        start=pd.Series(o[::12]).groupby(key).transform('first').to_numpy().repeat(12)
        yield label,o/start-1

def main():
    # Derive sign and tail cutoffs from training observations only.
    out=[]
    paper=forward(12)
    legs={'Pair':eod,'Mon':-((wd==0)&(month>=7)).astype(float).repeat(12),
          'Tuesday open':((W==1)&(hr==0)&(prev<0).repeat(12))*1.,
          'Tuesday rest':-((W==1)&(hr>0)&(pre[::12]>0).repeat(12)).astype(float),
          'Friday':(W==4)*1.,'AR':short,'Wednesday':-((W==2)&(hr>=6)).astype(float)}
    for label,x in signals():
        train=(Y<=2024)&(ix>=720)&np.isfinite(x)
        cut=np.percentile(x[train],[10,90])
        mean=x[train].mean()
        for spec in ['linear','tails',*legs]:
            u=(x>cut[1])*1.-(x<cut[0])*1. if spec=='tails' else x
            if np.std(u[train])<1e-10: continue
            y=paper if spec in ['linear','tails'] else r*legs[spec]
            valid=np.isfinite(y+x)&(ix>=720)
            if spec not in ['linear','tails']:
                valid&=legs[spec]!=0
            i=valid&(Y<=2024)&(ix+12<=ix[later][0])
            j=valid&later
            mu=u[i].mean()
            intercept=y[i].mean()
            def stats(m):
                val=(u[m]-mu)*(y[m]-intercept)
                weeks=week[m]
                cash=np.bincount(weeks-weeks.min(),val)
                return ttest_1samp(cash,0)
            a,b=stats(i),stats(j)
            if np.isfinite(a.statistic+b.statistic):
                out.append([label,spec,a.statistic,b.statistic,a.pvalue,b.pvalue])
    t=pd.DataFrame(out,columns=['signal','spec','t_early','t_late','p_early','p_late'])
    t['BH_late']=false_discovery_control(t.p_late.to_numpy())
    t['consistent']=t.t_early*t.t_late>0
    t['weakest_p']=t[['p_early','p_late']].max(axis=1)
    t.to_csv(ROOT/'mid_screen.csv',index=False)
    print('All valid tests, sign agreements, nominal both below .05 agreeing, both with late BH below .05')
    print(len(t),sum(t.consistent),sum(t.consistent&(t.weakest_p<.05)),sum(t.consistent&(t.p_early<.05)&(t.BH_late<.05)))
    print(t[t.consistent].nsmallest(6,'weakest_p').round(4).to_string(index=False))
    # Marginal backtest of the two nominal hits. Remove one short lot on positive
    # disagreement and increase the short on negative disagreement, avoiding known pairs.
    for name,x in signals():
        if name in ('news divergence 6','news divergence 12'):
            v=x*(-legs['Tuesday rest'])*(1-eod)
            print(name,'changed bars',sum(v!=0),'net changes and turnover, early, late, double fee late, delayed late')
            for m,rate,lag in [(~later,fee,0),(later,fee,0),(later,fee*2,0),(later,fee,1)]:
                w=combined(v)
                print(np.round([simulate(w,m,rate,lag)['sr']-simulate(base,m,rate,lag)['sr'],
                           sum(abs(np.diff(w[m])))-sum(abs(np.diff(base[m])))],4))
    # Paired forecast comparisons.
    m,ids=moving(Y>=2021)
    obs=np.sqrt((np.log1p(r)**2).reshape(D,12).mean(1))
    v=np.sqrt(pd.Series(np.log1p(r)**2).rolling(60).mean().shift().to_numpy()[::12])
    z=days[m[::12]].reshape(-1,5)[ids].reshape(len(ids),-1)
    def corr(a,b):
        good=np.isfinite(a+b)
        u=np.where(good,a-np.nanmean(a,axis=1)[:,None],0)
        w=np.where(good,b-np.nanmean(np.where(good,b,np.nan),axis=1)[:,None],0)
        return (u*w).sum(1)/np.sqrt((u*u).sum(1)*(w*w).sum(1))
    def gain(x):
        return np.concatenate([corr(x[q],obs[q])-corr(v[q],obs[q]) for q in np.array_split(z,25)])
    print('36h EWMA minus boxcar r, paired block CI',ci(gain(ew(36)[::12])))
    print('AR fixed cutoff vs log-RMS normalized entry')
    ar=n[(n.category=='ANALYST_RESEARCH')&(n.sentiment=='negative')].bar.to_numpy()
    ar=ar[(ar>=60)&(ar+12<=N)]
    scale=np.sqrt(pd.Series(np.log1p(r)**2).rolling(60).sum().shift().to_numpy())
    for k in [0.3,0.4,0.5,.75,1.]:
        print(k,summary(paper[ar[pre[ar]>scale[ar]*k]]))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
