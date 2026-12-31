"""Forward checks, negative controls and execution sensitivity. No network access."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from deep_check import (X, Y, R, V, VW, P, CORE, LOW, BREAK, N, TEST, strengths, sim,
                        DATES, h, d, news, forecast, HERE, COST, price, yr)
from feature_lab import residualize


def rank_news():
    # Positive control. Do not partial out the deployed signal. Adjust for the
    # historical calendar, macro and streak rules only where they were present.
    bins={}
    for name,m in strengths.items():
        if 'intraday' in name:
            continue
        for cut in [0,.3,.4,.5,.55,.60,.65,.7,.75,.8,.85]:
            tag='any' if not cut else f'high {cut:.2f}'
            bins[name+' '+tag]=(m>0 if not cut else m>=cut)
            if cut:
                bins[name+f' low {cut:.2f}']=(m>0)&(m<cut)
    f=pd.DataFrame(bins).astype(float)
    scores=[]
    for lo,hi,name in [(0,BREAK,'early'),(BREAK,N,'late')]:
        control=X[lo:hi,:5] if not lo else X[lo:hi,:1]
        w=residualize(control,f.to_numpy()[lo:hi])
        e=residualize(control,Y[lo:hi])
        eff=(w**2).sum(0)**2/np.maximum((w**4).sum(0),1e-10)
        ok=eff>=15
        block=np.add.reduceat(w[:,ok]*e[:,None],np.arange(0,len(w),5),axis=0)
        block/=np.maximum(1e-12,np.linalg.norm(block,axis=0))
        z=block.sum(0)
        rng=np.random.default_rng(923+lo)
        maxima=np.max(np.abs(rng.choice([-1.,1.],size=(9999,len(block)))@block),axis=1)
        prob=(1+(maxima[:,None]>=abs(z)).sum(0))/10000
        result=pd.DataFrame({name:z,name+' max p':prob},index=f.columns[ok]).sort_values(name,key=abs,ascending=False)
        print(name,len(z),'eligible pre-open tests')
        print(result.head(5).round(4).to_string())
        scores.append(result)
    joined=pd.concat(scores,axis=1)
    print(joined.reindex(['PRODUCTION positive pre_open high 0.60','PRODUCTION positive pre_open low 0.55']).round(5))
    joined.to_csv(HERE/'threshold_tests.csv')
    best=joined.index[0]
    direction=int(np.sign(joined.iloc[0,0]))*f[best].to_numpy()
    print('Top early screen',best,'late replay',sim(BREAK,N,direction=direction))


def placebo():
    # Random phase within each month keeps local frequency and most signal runs intact.
    rng=np.random.default_rng(45128)
    months=DATES.dt.to_period('M')
    shifts=np.empty((4999,N-BREAK),dtype=bool)
    for period in months.iloc[BREAK:].unique():
        rows=np.flatnonzero(months.iloc[BREAK:].to_numpy()==period)
        shifts[:,rows]=CORE[BREAK:][rows[(np.arange(len(rows))+rng.integers(len(rows),size=(len(shifts),1)))%len(rows)]]
    means=(shifts @ Y[BREAK:])/CORE[BREAK:].sum()
    observed=Y[BREAK:][CORE[BREAK:]].mean()
    print('month phase placebo',observed,'null 1/50/99%',np.quantile(means,[.01,.5,.99]),'one-sided p',(1+(means<=observed).sum())/5000)
    np.save(HERE/'phase_null.npy',means)
    # Negative direction across independent calendar years and robustness to deleting a year.
    for year in range(2021,2027):
        keep=(yr==year).to_numpy()
        idx=np.flatnonzero(keep)
        a=Y[keep&CORE]
        print(year, len(a), 'difference vs other days',round(a.mean()-Y[keep&~CORE].mean(),2),
              'replay',np.round(sim(int(idx[0]),int(idx[-1])+1),5))
    ratios=[]
    for i in range(BREAK,N,65):
        end=min(i+65,N)
        hh,_=sim(BREAK,N,details=True)
        kept=np.delete(hh,np.arange(i-BREAK,end-BREAK),axis=0)
        ratios.append(kept.mean()/kept.std(ddof=1))
    print('late deleting each 65-day block',np.round(ratios,5))


def risk():
    # Fit a volatility model once, on the early period only. No chosen direction.
    volume=d.volume_lots.to_numpy()
    spread=h.avg_spread_usd.to_numpy().reshape(N,12).mean(1)
    widths=((h.high-h.low)/h.open).to_numpy().reshape(N,12).mean(1)*1e4
    absolute=(np.abs(R).mean(1)**2)*(np.pi/2)
    def lag(a):
        return np.r_[a[0],a[:-1]]
    def geom(a):
        return np.exp(pd.Series(np.log(a)).ewm(span=8,adjust=False).mean().shift().bfill().to_numpy())
    candidates={'deployed':VW,'abs move':forecast(absolute)}
    for label,arr in [('close model',[VW,lag(V),forecast(V,20),forecast(absolute)]),
                      ('liquidity model',[VW,lag(V),forecast(V,20),forecast(absolute),
                                          lag(volume),lag(spread),geom(volume),geom(spread),geom(widths)])]:
        A=np.column_stack([np.ones(N),np.log(np.column_stack(arr))])
        train=slice(60,BREAK)
        coef=np.linalg.lstsq(A[train], np.log(V[train]),rcond=None)[0]
        pred=np.exp(A@coef)
        candidates[label]=pred*(V[train]/pred[train]).mean()
    report=pd.DataFrame({'day':DATES,'actual':V,**candidates})
    report.to_csv(HERE/'risk_paths.csv',index=False)
    for label,a in candidates.items():
        for lo,hi in [(BREAK,N),(1048,1309),(1309,N)]:
            ratio=V[lo:hi]/a[lo:hi]
            loss=(ratio-np.log(ratio)-1).mean()
            print(label,lo,hi,'correlation, QLIKE, return, Sharpe',np.round(
                [np.corrcoef(a[lo:hi],V[lo:hi])[0,1],loss,*sim(lo,hi,forecast_path=a)[:2]],5))
    for label,a in [('volume',lag(volume)),('spread',lag(spread)),('variance EWMA',VW)]:
        print(label,'correlations with next variance then signed return')
        for lo,hi in [(60,BREAK),(1048,1309),(1309,N)]:
            print(lo,np.corrcoef([a[lo:hi],V[lo:hi],Y[lo:hi]])[0,1:].round(3))
    for k in [slice(0,BREAK),slice(BREAK,N)]:
        print('hourly mean relative variance',(R[k]**2/V[k,None]).mean(0).round(2))


def intraday():
    for key in ('GEOPOLITICS negative intraday','PHYSICAL_DEMAND negative intraday'):
        g=news[news.bucket==key].sort_values('tradable_from_bar').groupby('day').first()
        days=g.index.to_numpy()
        entry=g.tradable_from_bar.dt.hour.to_numpy()-8
        for lo,hi in [(0,BREAK),(1048,1309),(1309,N)]:
            mask=(days>=lo)&(days<hi)&~CORE[days]
            j=days[mask]
            op=price[12*j+entry[mask]-1]
            end=price[12*j+(entry[mask] if key.startswith('GEO') else 11)]
            pnl=(op*(1-COST)-end*(1+COST))/op*1e4
            print(key,lo,len(j),'mean net bp',pnl.mean().round(2),'wins',sum(pnl>0),'t',round(ttest_1samp(pnl,0).statistic,2))
    for k in [2,3,4]:
        m=(np.arange(N)>=BREAK)&~CORE
        print('morning',k,np.corrcoef(R[m,:k].sum(1),R[m,k:].sum(1))[0,1].round(3))


if __name__=='__main__':
    rank_news()
    placebo()
    risk()
    intraday()
