"""Calendar-matched negative controls and forecast confidence intervals, challenge 15."""
import numpy as np
import pandas as pd
from research15 import (Y,W,N,hr,r,n,ix,o,c,fee,pre,short,base,combined,simulate,score,eod,train,
    valid,later,year,allbars,days,wd,shift,move,roll)
from robustness15 import forecasts,moving,paired,ci,complete,panel,risk_rules
from scipy.stats import ttest_ind
from threadpoolctl import threadpool_limits
from contextlib import redirect_stdout
from io import StringIO

def placebos():
    # Rotate complete Monday-Friday blocks within each year. Never trade the rotated
    # series. These are reference distributions for already identified signals.
    net={}
    ar=n[n.category=='ANALYST_RESEARCH']
    negative=np.isin(ix,ar.bar[ar.sentiment=='negative'])
    signed=np.bincount(ar.bar,np.where(ar.sentiment=='positive',1.,-1.),minlength=N)[:N]
    for y in range(2021,2027):
        z=complete(Y==y)
        size=z.sum()//60
        net[y]={}
        def rotations(x):
            v=x[z].reshape(size,60)
            return v[(np.arange(size)-np.arange(size)[:,None])%size].reshape(size,-1)
        # All histories start fresh for analyst lookback/holding timers, except price warmup.
        def last(mark):
            idx=np.arange(mark.shape[1])
            prev=np.maximum.accumulate(np.where(mark,idx,-100),axis=1)
            return prev,idx-prev<12
        def cash(w):
            w=w.astype(float)
            w[:,0]=0
            pnl=((c-o)[z]*w-fee*o[z]*abs(np.diff(w,axis=1,prepend=0))).sum(1)
            return 25*(pnl-fee*abs(w[:,-1])*c[z][-1])
        net[y]['Pair']=cash(rotations(eod))
        # Recompute eligibility after shifting raw analyst publications.
        news=rotations(negative)
        _,on=last(news&(pre[z]>.01))
        net[y]['Analyst after rally']=cash(-on.astype(float))
        news=rotations(signed)
        s=np.c_[np.zeros(len(news)),news.cumsum(axis=1)]
        prev=s[:,:-1]-s[:,np.maximum(0,np.arange(news.shape[1])-12)]
        idx,on=last(prev*news<0)
        net[y]['Analyst conflict']=cash(np.sign(np.take_along_axis(news,idx.clip(0),axis=1))*on)
        net[y]['Pair next week']=cash(rotations(panel['pair lag 5d first 12h']))
        net[y]['Thursday 14h']=cash(rotations(panel['Thu 14h drift']))
        net[y]['Monday after tail']=cash(rotations(panel['Mon prev tail']))
    rng=np.random.default_rng(1500)
    rows=[]
    for key in net[2021]:
        recent=np.add.outer(net[2025][key],net[2026][key]).ravel()
        early=sum(net[y][key][0] for y in range(2021,2025))
        earlier=sum(rng.choice(net[y][key],size=20000) for y in range(2021,2025))
        p1=(1+sum(earlier>=early-.00001))/20001
        p2=np.mean(recent>=recent[0]-.00001)
        rows.append([key,early,p1,recent[0],np.median(recent),p2,len(recent)])
    tbl=pd.DataFrame(rows,columns=['signal','early dollars','early p','late dollars','late median','late p','late draws'])
    print("Calendar-matched timing comparison, one lot, costs, one-sided empirical upper tail")
    print(tbl.round(5).to_string(index=False))
    return tbl

def qlike():
    with redirect_stdout(StringIO()):
        rules=risk_rules()
    rv,v5,pred,avg=forecasts()
    m,ids=moving(Y>=2022)
    z=m[::12]
    ref=paired(base,m,ids)
    print('2022-26 paired four-week resampling vs live sizing. Annual refits, same dataset.')
    for name,w in rules.items():
        if name!='bot':
            q=paired(w,m,ids)-ref
            print(name,ci(q),round(np.mean(q>0),4))
    def loss(v):
        ratio=rv[z]/v[z]
        return ratio-np.log(ratio)-1
    for name,v in [('Expanding mean',avg),('5-day RMS',v5)]:
        gain=loss(v)-loss(pred)
        samples=gain.reshape(-1,5).mean(1)[ids].mean(1)
        print('QLIKE reduction vs',name,round(gain.mean(),5),ci(samples))
    print('Day-open 60-bar RMS vs HAR, conditional model disagreement per day')
    for y in range(2022,2027):
        b=year==y
        print(y,round(np.mean((v5[b]>.004**2)!=(pred[b]>.004**2)),3))
    # Segment-specific variance on the same dates, inference resamples weeks.
    v=(r.reshape(-1,12)[z]**2)
    print("Hourly volatility, 08 / midday / 19, RMS bp")
    for j in range(2022,2027):
        a=v[year[z]==j]
        print(j,np.round(1e4*np.sqrt([a[:,0].mean(),a[:,4:6].mean(),a[:,-1].mean()]),2))
    a=v[:,0].reshape(-1,5).sum(1)[ids].mean(1)
    b=v[:,4:6].mean(axis=1).reshape(-1,5).sum(1)[ids].mean(1)
    print('Opening vs midday RMS ratio',ci(np.sqrt(a/b)))

def selected():
    # Combine a few explanatory controls to distinguish the two Thursday mechanisms.
    from verify15 import has_prod,rd,thu
    from scipy.stats import ttest_1samp
    delta=o[6::12]/o[::12]-1
    after=c[11::12]/o[6::12]-1
    for era in [year<2025,year>=2025]:
        z=era&thu
        after_demeaned=after.copy()
        for status in (True,False):
            mask=z&(has_prod==status)
            after_demeaned[mask]-=after[mask].mean()
        print('Thursday sign-following before/after subtracting mean per production group in era. Descriptive only.')
        for a in [after,after_demeaned]:
            v=np.sign(delta[z])*a[z]
            print(round(v.mean()*1e4,3),round(ttest_1samp(v,0).statistic,3))
    # Block-bootstrap an interaction rather than inferring a change from two separate p-values.
    g=(o[11::12]>o[::12])
    masks=[(wd==0)&(year>=2021)&(year<2025),(wd==0)&(year>=2025)]
    x=r[11::12]*1e4
    rng=np.random.default_rng(917)
    changes=[]
    for m in masks:
        j=days[m]
        s=rng.integers(0,len(j)-3,(5000,int(np.ceil(len(j)/4))))
        indices=j[(s[:,:,None]+np.arange(4)).reshape(5000,-1)[:,:len(j)]]
        def mean_if(mask):
            return (x[indices]*mask).sum(1)/mask.sum(1)
        changes.append(mean_if(g[indices])-mean_if(~g[indices]))
    print('Monday final-hour difference by prior intraday sign, change late minus early bp',ci(changes[1]-changes[0]))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        placebos()
        qlike()
        selected()
