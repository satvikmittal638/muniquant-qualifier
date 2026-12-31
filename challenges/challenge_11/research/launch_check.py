"""Offline decision checks for challenge 11. Only the three local CSVs are used."""
import numpy as np
import pandas as pd
from scipy.stats import beta, norm, kstest
from scipy.optimize import minimize
from scipy.special import expit
from deep_check import (N,BREAK,TEST,V,P,CORE,price,h,news,n,START,LOT_T,COST,
                        R,Y,HERE,sim,DATES,SEGMENTS,strengths)

def describe():
    dt=pd.to_datetime(n.timestamp)
    print('rows, exact hours, repeats, max',len(dt),sum(dt.dt.minute==0),dt.duplicated().sum(),dt.value_counts().max())
    print('increments',n.news_id.str[-6:].astype(int).diff().value_counts().to_dict())
    park=(np.log(h.high/h.low)**2/(4*np.log(2))).to_numpy()
    oc=np.log(h.close/h.open).to_numpy()**2
    for sel in [slice(None),slice(0,BREAK*12),slice(BREAK*12,None)]:
        print('Parkinson/OC',park[sel].sum()/oc[sel].sum())
    gap=np.diff(np.r_[-100,np.flatnonzero(CORE)])
    ids=np.flatnonzero(CORE)
    for ok in [gap==1,(gap>1)&(gap<5),gap>=5,strengths['PRODUCTION negative pre_open'].values[ids]>=.6]:
        idx=ids[ok&(ids>=BREAK)]
        print('recent gap or conflict',len(idx),round(Y[idx].mean(),2))
    # Scan Welch splits with at least 40 observations on each side.
    for name,vals,dates in [('vol',np.sqrt(V),DATES),('production',Y[CORE],DATES[CORE].reset_index(drop=True))]:
        cut=np.arange(40,len(vals)-39)
        stats=[abs(vals[:k].mean()-vals[k:].mean())/np.sqrt(vals[:k].var(ddof=1)/k+vals[k:].var(ddof=1)/(len(vals)-k)) for k in cut]
        for minimum in [40,60]:
            k=cut[minimum-40+np.argmax(stats[minimum-40:len(stats)-(minimum-40)])]
            print(name,minimum,'max t',dates.iloc[k],k, np.round([stats[k-40],vals[:k].mean(),vals[k:].mean()],3))
    records=[]
    # Lag aggregate signals by a day so all inputs are known before the trade.
    grouped=news.assign(signed=news.strength*news.side).groupby(['day','category'])
    for field,raw in [('net',grouped.signed.sum()),('count',grouped.size())]:
        panel=raw.unstack(fill_value=0).reindex(range(N),fill_value=0)
        for span in [3,5,10,20]:
            rolling=panel.rolling(span).sum().shift()
            for category,x in rolling.items():
                row=dict(field=field,category=category,span=span)
                for name,lo,hi in [('early',span,BREAK),('recent',BREAK,N)]:
                    keep=np.arange(lo,hi)[~CORE[lo:hi]]
                    row[name]=np.corrcoef(x.to_numpy()[keep],Y[keep])[0,1]
                records.append(row)
    table=pd.DataFrame(records).sort_values('recent',key=abs,ascending=False)
    print('prior-day sums on idle days',len(table),table.head(4).round(4).to_string(index=False))
    table.to_csv(HERE/'accumulation.csv',index=False)
    print('one-sided Gaussian fixed look power',norm.cdf(np.sqrt([10,15,20,33])*66.9/126.3-norm.ppf(.95)))
    # Illustrate repeated testing at the same nominal 5% cutoff.
    z=np.random.default_rng(11).standard_normal((50000,33)).cumsum(1)/np.sqrt(np.arange(1,34))
    print('any false alarm on looks 10 to 33',np.mean(z[:,9:].max(1)>norm.ppf(.95)))

def mixture(early=True):
    sub=news[news.day<BREAK] if early else n
    bg=sub.loc[~sub.category.isin(['TRADE_POLICY','MACRO','PRODUCTION']),'strength'].to_numpy()
    bg=bg.clip(.0001,.9999)
    a,b,*_=beta.fit(bg,floc=0,fscale=1)
    print('background',early,len(bg),a,b,kstest(bg,beta(a,b).cdf).pvalue)
    values=news[(news.day<BREAK)&(news.bucket=='PRODUCTION positive pre_open')].strength.to_numpy()
    def loss(params):
        pi=expit(params[0])
        return -np.log((1-pi)*beta.pdf(values,a,b)+pi*beta.pdf(values,*params[1:])).sum()
    fit=minimize(loss,[1.5,15.,4.],method='L-BFGS-B',bounds=[(-8,8),(1,100),(1,100)])
    assert fit.success
    s,u,v=fit.x
    print('signal',len(values),expit(s),u,v)
    def prob(x):
        return expit(s+beta.logpdf(x,u,v)-beta.logpdf(x,a,b))
    print('posterior',prob(np.array([.5,.55,.6,.65,.7,.75,.85])).round(3))
    w=prob(np.clip(P,.0001,.9999))
    return np.where((P>0)&(w>=.25),w,0.)

px=price.tolist()
def run(lo,hi,weight=CORE,large=False,clip=5,sl=None,tp=None,rounding=round,fast=False,decay=False,fee=COST):
    # Whole lots. Exit a stopped day at the triggering bar close and wait until the next day.
    eq=START
    pos=0
    budget=.5 if large else .2
    ceiling=.9 if large else .25
    maxlots=15 if large else 5
    var=900.
    for t in range(max(0,lo-60),lo):
        var+=2/9*(V[t]-var)
    cusum=0.
    pnl=np.zeros((hi-lo)*12)
    for j in range(lo,hi):
        entry=px[12*j if j==lo else 12*j-1]
        units=eq/(entry*LOT_T*(1+COST))
        raw=units*budget*(900/max(1,var))**.75*weight[j]
        if decay and cusum>=5:
            raw*=.5
        target=-min(int(rounding(raw)),int(ceiling*units),maxlots)
        for i in range(max(12*lo+1,12*j),12*j+12):
            k=i-lo*12
            if target!=pos:
                delta=max(-clip,min(clip,target-pos))
                cost=abs(delta)*px[i-1]*LOT_T*fee
                pnl[k-1]-=cost
                eq-=cost
                pos+=delta
            pnl[k]=pos*LOT_T*(px[i]-px[i-1])
            eq+=pnl[k]
            if pos and (sl or tp):
                r=(px[i]/entry-1)*1e4
                if (sl and r>=sl) or (tp and r<=-tp):
                    target=0
        if CORE[j]:
            cusum=max(0,cusum+(Y[j]+33.45)/126.3)
        gain=.5 if fast and V[j]>2*var else 2/9
        var+=gain*(V[j]-var)
    pnl[-1]-=abs(pos)*px[12*hi-1]*LOT_T*fee
    x=pnl/(START+np.r_[0.,pnl.cumsum()[:-1]])
    return x.mean()/x.std(ddof=1),pnl.sum()/START

if __name__=='__main__':
    describe()
    mixture(False)
    w=mixture()
    table=[]
    for label,kw in [('core',{}),('binary .55',dict(weight=P>=.55)),('mixture',dict(weight=w)),
                     ('50 instant',dict(large=True,clip=15)),('50 mix instant',dict(large=True,weight=w,clip=15)),
                     ('50 mix staged',dict(large=True,weight=w)),('fast risk',dict(fast=True)),
                     ('decay',dict(decay=True)),('floor',dict(rounding=np.floor)),('ceil',dict(rounding=np.ceil)),
                     *[(f'stop {k}',dict(sl=k)) for k in (100,150,200)],
                     *[(f'take {k}',dict(tp=k)) for k in (100,150,200)]]:
        row={'variant':label}
        for period,(lo,hi) in {**SEGMENTS,'2025':(1048,1309),'2026':(1309,N)}.items():
            sr,net=run(lo,hi,**kw)
            if label=='core':
                assert np.allclose([net,sr],sim(lo,hi)[:2],rtol=0,atol=1e-10)
            row[period]=sr
            if period=='late':
                row['net']=net
        row['double_fees']=run(BREAK,N,fee=COST*2,**kw)[0]
        table.append(row)
    report=pd.DataFrame(table)
    print(report.round(5).to_string(index=False))
    report.to_csv(HERE/'launch_comparison.csv',index=False)

    results={}
    for label,kw in [('core',{}),('mixture',dict(weight=w)),('fast risk',dict(fast=True)),
                     ('decay',dict(decay=True)),('stop 100',dict(sl=100))]:
        series=np.array([run(i,i+170,**kw)[0] for i in range(N-169)])
        results[label]=series
        print(label,'rolling all min, median, recent min, median, recent better than core',
              np.round([series.min(),np.median(series),series[BREAK:].min(),np.median(series[BREAK:]),
                        sum(series[BREAK:]>results['core'][BREAK:])],5))
    pd.DataFrame(results,index=DATES.iloc[:N-169]).to_csv(HERE/'launch_windows.csv')
