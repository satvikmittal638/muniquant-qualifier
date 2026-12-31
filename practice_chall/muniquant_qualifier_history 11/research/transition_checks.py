"""Tests of timing selection and volatility-sensitive null models."""
import math
import numpy as np
import pandas as pd
from scipy.stats import chi2
from deep_check import Y,R,CORE,BREAK,N,strengths,HERE,DATES
from transitions import prior,lag,event,late,other

def lb(z,lags):
    # FFT correlation with zero padding, no wraparound.
    x=z-z.mean(axis=-1,keepdims=True)
    n=z.shape[-1]
    size=1 << (2*n-1).bit_length()
    cov=np.fft.irfft(abs(np.fft.rfft(x,size))**2,size)[...,:max(lags)+1]
    ac=cov[...,1:]/cov[...,:1]
    return n*(n+2)*np.cumsum(ac**2/(n-np.arange(1,max(lags)+1)),axis=-1)[...,np.array(lags)-1]

def diagnostics():
    rng=np.random.default_rng(8152)
    y=R[late].copy()
    for eligible in (CORE[late],~CORE[late]):
        y[eligible]-=y[eligible].mean()
    for name,x,lags in [('day',y.sum(1),[1,5,10,20]),('hour',y.ravel(),[1,3,12,24,60])]:
        q=lb(x,lags)
        q2=lb(x**2,lags)
        p=chi2.sf(q,lags)
        # Randomize signs but preserve each hour's magnitude and the sequence of risk regimes.
        draws=np.vstack([lb(rng.choice([-1.,1.],size=(100,len(x)))*x,lags) for _ in range(50)])
        corrected=(1+(draws>=q).sum(axis=0))/(len(draws)+1)
        print(name,'lags',lags,'Q',q.round(3),'p',p.round(5),'sign randomization p',corrected.round(5))
        print(name,'squares Q',q2.round(3),'p',chi2.sf(q2,lags))
    energy=abs(np.fft.rfft(y.sum(1))[1:])**2
    g=energy.max()/energy.sum()
    prob=sum((-1)**(k+1)*math.comb(len(energy),k)*(1-k*g)**(len(energy)-1) for k in range(1,int(1/g)+1))
    print('Fisher g and classical p',g,prob)

def screening():
    # Compare rules only on days for which the primary strategy would otherwise be flat.
    eligible=late&~CORE
    z={}
    for label,s in strengths.items():
        values=s.to_numpy()
        for cutoff in [.001,.60]:
            for gap in [1,2,3,4,5]:
                z[f'{label} {cutoff} lag {gap}']=np.r_[np.zeros(gap),values[:-gap]>=cutoff]
    for h in range(12):
        z[f'hour {h+8} continuous']=lag[:,h]
        for th in [0,25,40,50,60,75,100]:
            z[f'hour {h+8} fade {th}']=-np.sign(lag[:,h])*(abs(lag[:,h])>th)
    data=pd.DataFrame(z).to_numpy()[eligible]
    data-=data.mean(0)
    ok=(data.var(0)>1e-12)&((data**2).sum(0)**2>=15*(data**4).sum(0))
    labels=np.array(list(z))[ok]
    data=data[:,ok]
    print('predictors',len(labels),'before horizons')
    rng=np.random.default_rng(1126)
    for width in [1,5,10]:
        cols=[]
        dates=np.flatnonzero(eligible)-BREAK
        for series in [Y,R[:,0],Y-R[:,0]]:
            resid=series[eligible]-series[eligible].mean()
            x=np.zeros((N-BREAK,len(labels)))
            x[dates]=data*resid[:,None]
            sums=np.add.reduceat(x,np.arange(0,N-BREAK,width),axis=0)
            cols.append(sums/np.maximum(np.linalg.norm(sums,axis=0),1e-10))
        mat=np.column_stack(cols)
        names=np.concatenate([np.char.add(labels,' | '+h) for h in ['day','opening','later']])
        observed=mat.sum(0)
        keys=['PRODUCTION positive pre_open 0.6 lag 1 | day',
              'PRODUCTION positive pre_open 0.6 lag 1 | opening',
              'PRODUCTION positive pre_open 0.6 lag 1 | later',
              'hour 19 continuous | day','hour 19 fade 50 | day']
        idx=[list(names).index(k) for k in keys]
        maxima=[]
        specific=[]
        for _ in range(20):
            sample=abs(rng.choice([-1.,1.],size=(250,len(mat)))@mat)
            maxima.extend(sample.max(1))
            specific.append(sample[:,idx])
        mx=np.array(maxima)
        pmax=(1+len(mx)-np.searchsorted(np.sort(mx),np.abs(observed)))/(1+len(mx))
        pu=(1+(np.vstack(specific)>=abs(observed[idx])).sum(0))/(1+len(mx))
        print('block',width,'family size',len(names),'number below .05',sum(pmax<.05))
        for k,t in enumerate(idx):
            print(names[t],round(observed[t],3),'single, family',round(pu[k],4),round(pmax[t],4))
        if width==5:
            table=pd.DataFrame({'hypothesis':names,'score':observed,'p_max':pmax})
            table.sort_values('score',key=abs,ascending=False).to_csv(HERE/'lag_screen.csv',index=False)


def location_placebo():
    # Alternative timing null. Permute whole-day return paths of otherwise flat days
    # within each month. Retain all news dates, seasonal means, and within-day returns.
    rng=np.random.default_rng(18)
    arr=np.column_stack([Y,R[:,0],Y-R[:,0]])
    dates=DATES.dt.to_period('M').to_numpy()
    null=np.zeros((9999,3))
    for month in np.unique(dates[late]):
        group=np.flatnonzero((dates==month)&late&~CORE)
        count=event[group].sum()
        if count:
            choose=rng.permuted(np.broadcast_to(group,(len(null),len(group))),axis=1)[:,:count]
            null+=arr[choose].sum(1)
    actual=arr[event&late].mean(0)
    null/=sum(event&late)
    p=(1+(abs(null-null.mean(0))>=abs(actual-null.mean(0))).sum(0))/(len(null)+1)
    print('month-matched placebo gross bp, null mean, unadjusted two-sided p')
    print(actual.round(3),null.mean(0).round(3),p)
    print('rebound top contributions')
    events=arr[event&late]
    for k in [0,1,3,5,8]:
        print('delete largest',k,'per column',np.sort(events,axis=0)[:len(events)-k].mean(0).round(2))
    print('lag 19 influence')
    gain=prior[late&~CORE]
    ret=Y[late&~CORE]
    for k in [0,1,3,5,8]:
        idx=np.argsort(gain*ret)[k:]
        print('delete strongest negative products',k,'corr',round(np.corrcoef(gain[idx],ret[idx])[0,1],3))

if __name__=='__main__':
    diagnostics()
    screening()
    location_placebo()
