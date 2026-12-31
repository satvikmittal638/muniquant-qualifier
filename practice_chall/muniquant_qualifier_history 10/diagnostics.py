"""Audit the challenge 10 hypotheses, stress-test timing and draw a diagnostic chart."""
from __future__ import annotations
import os
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from backtest import (H,N,T,O,C,D,R,YEAR,HOUR,ND,SHORT,EP,EN,INV,CORE,LIVE,PRIOR,RESIZED,FEE,SIGMA,
                      lag,roll,events,morning,simulate,windows,HERE,replay)
from screen import blocks, max_test

CLUSTER=N.groupby('tradable_from_bar').size().reindex(T,fill_value=0).to_numpy()>=2
CUT=np.flatnonzero(YEAR>=2025)[0]
CANDIDATES={
    'Current':LIVE,
    'Baseline':CORE,
    'Before resizing':PRIOR,
    'Resized':RESIZED,
    'Streak alone':SHORT,
    'Positive energy':EP*3,
    'Negative energy intraday':EN*1,
    'No negative energy':SHORT+3*EP,
    'Reduce solo positive to 2':CORE-EP*(~CLUSTER),
    'Reduce solo positive to 1':CORE-2*EP*(~CLUSTER),
    'Reduce intraday positive to 2':CORE-EP*(HOUR>8),
    'Morning alone':morning(),
    'Add morning':CORE+morning(),
    'Inventory alone':1*(roll(INV,3)>0)
}


def hypothesis_checks():
    simple=(C/O-1)*1e4
    daily=(D.close/D.open-1)*1e4
    print('Headlines',len(N),'distinct',N.headline.nunique())
    print('Hourly autocorrelation', [round(pd.Series(simple).autocorr(i),4) for i in range(1,5)])
    clean=~(roll(lag(INV,-1),9)>0)
    print('Outside inventory events', [round(np.corrcoef(simple[k:][keep],simple[:-k][keep])[0,1],4)
          for k in (2,3) for keep in [(clean[k:] & clean[:-k])]])
    for k in (6,12):
        print('Variance ratio',k,np.var(roll(R,k)[k-1:])/(k*np.var(R)))
    for group in [HOUR,T.dayofweek*100+HOUR]:
        print('Largest hourly |t|',pd.Series(simple).groupby(group).apply(lambda a:abs(a.mean()/a.sem())).max())
    for group in [D.index.dayofweek,D.index.month,D.index.day]:
        print('Largest daily |t|',daily.groupby(group).apply(lambda a:abs(a.mean()/a.sem())).max())
    print('Largest |daily acf| lags 1-20',max(abs(daily.autocorr(i)) for i in range(1,21)))
    x=R.reshape(ND,12)
    m=x[:,1:4].sum(1)
    q=x[:,4:7].sum(1)
    print('Morning correlation',np.corrcoef(m,q)[0,1])
    print('By year',[(i,np.corrcoef(m[g],q[g])[0,1].round(3)) for i in range(2021,2027)
                      for g in [D.index.year==i]])
    print('Morning excluding three same-sign moves',np.corrcoef(m[g:=abs(np.sign(x[:,1:4]).sum(1))<3],q[g])[0,1])
    z=lag(roll(R,3))/(SIGMA*np.sqrt(3))
    future=lag(roll(R,3),-2,np.nan)
    fade=-np.sign(z)*future
    print('All hours score correlation',np.corrcoef(z[96:-2],future[96:-2])[0,1])
    vr=lag(H.volume_lots.to_numpy())/np.maximum(1,lag(roll(H.volume_lots,24))/24)
    for lo,hi in [(0,.5),(.5,1),(1,1.5),(1.5,2),(2,2.5),(2.5,100)]:
        mask=(abs(z)>=lo)&(abs(z)<hi)
        print('Absolute z',lo,'gross fade bp',*[round(np.nanmean(fade[mask & g]),2)
              for g in [YEAR>0,YEAR>=2025]])
    for v in [vr>1.96,vr<=1.96]:
        print('Volume split |z|>1.5',*[round(np.nanmean(fade[v&(abs(z)>1.5)&g]),2)
              for g in [YEAR>0,YEAR>=2025]])
    print('News audit, per headline and per executable bar')
    for name,mask,horizon in [('energy',EP,1),('inventory',INV,3)]:
        p=(lag(C,1-horizon,np.nan)/O-1)*1e4
        a=N[(N.category=='ENERGY_COSTS')&(N.sentiment=='positive')] if name=='energy' else N[
             (N.category=='INVENTORIES')&(N.sentiment=='negative')&(N.window=='intraday')]
        per_event=a.tradable_from_bar.map(pd.Series(p,index=T)).dropna()
        print(name,'events',len(per_event),per_event.mean(),ttest_1samp(per_event,0).statistic,
              'bars',mask.sum(),np.nanmean(p[mask]))
        print(per_event.groupby([a.timestamp.dt.year,a.timestamp.dt.month.gt(6)]).mean().unstack().round(1))
        print('lag -1 to 6',np.round([np.nanmean(lag(simple,-i,np.nan)[mask]) for i in range(-1,7)],2))
    print('Energy by holding horizon (2024 onward)')
    for k in range(1,7):
        target=(roll(EP,k)>0).astype(int)
        print(k,simulate(target,np.flatnonzero(YEAR>=2024)[0]).sharpe)
    a=N[(N.category=='ENERGY_COSTS')&(N.sentiment=='positive')&(N.timestamp.dt.year>=2024)]
    p=a.tradable_from_bar.map(pd.Series(simple,index=T))
    print(p.groupby(a.window).agg(['count','mean','sem']))
    print(p.groupby(pd.cut(a.strength,[0,.33,.67,1])).agg(['count','mean','sem']))
    print('Energy at distinct trade times by half-year')
    half=YEAR*2+(T.month.to_numpy()>6).astype(int)
    table=pd.DataFrame({name:pd.Series(p[mask]).groupby(half[mask]).mean()
                        for name,mask,p in [('Energy',EP,simple),('Inventory',INV,(lag(C,-2,np.nan)/O-1)*1e4)]})
    print(table.round(1))
    return table.iloc[-12:]


def break_scan():
    """Strongest change in mean. Block sign test across 18 pairs and all splits."""
    rng=np.random.default_rng(110)
    flips=rng.choice([-1.,1.],(5000,(ND+9)//10))
    maxima=np.zeros(len(flips))
    values=[]
    for cat in sorted(N.category.unique()):
        for sentiment in ['positive','negative']:
            ids=np.flatnonzero(events(cat,sentiment))
            a=R[ids]
            splits=np.arange(100,len(a)-99)
            # Difference in pre/post means divided by estimated standard error
            # under a common mean, allowing serial dependence within blocks.
            weights=(np.arange(len(a))[:,None]<splits)/splits-(np.arange(len(a))[:,None]>=splits)/(len(a)-splits)
            b=np.zeros((flips.shape[1],len(splits)))
            np.add.at(b,ids//120,(a-a.mean())[:,None]*weights)
            z=b/np.maximum(np.linalg.norm(b,axis=0),1e-9)
            j=np.abs(z.sum(0)).argmax()
            i=splits[j]
            values.append([cat,sentiment,T[ids[i]].date(),a[:i].mean(),a[i:].mean(),abs(z[:,j].sum())])
            maxima=np.maximum(maxima,np.abs(flips@z).max(1))
    df=pd.DataFrame(values,columns=['category','sentiment','date','pre','post','score'])
    df['p_max']=[(1+(maxima>=v).sum())/(1+len(maxima)) for v in df.score]
    print('Break scan, per distinct bar, log bp')
    print(df.nlargest(5,'score').round(4).to_string(index=False))
    df.to_csv(HERE/'breaks.csv',index=False,float_format='%.6f')


def bootstrap(paths,days=10):
    """Paired circular block bootstrap of complete daily vectors of hourly returns."""
    data=np.stack(paths,axis=1).reshape(-1,12,len(paths))
    n=len(data)
    rng=np.random.default_rng(220)
    starts=rng.integers(0,n,size=(5000,(n+days-1)//days))
    picks=((starts[:,:,None]+np.arange(days))%n).reshape(len(starts),-1)[:,:n]
    weights=np.zeros((len(starts),n))
    np.add.at(weights,(np.arange(len(starts))[:,None],picks),1)
    mean=weights@data.sum(1)/(n*12)
    moment=weights@(data**2).sum(1)/(n*12)
    return mean/np.sqrt(moment-mean**2)


def compare():
    results=[]
    paths=[]
    curves={}
    for name,p in CANDIDATES.items():
        v=simulate(p,CUT)
        paths.append(v.returns)
        w=windows(p)
        curves[name]=w.sharpe
        recent=w.loc['2025':]
        results.append(dict(name=name,SR=v.sharpe,net=v.net,trades=v.trades,hit=v.hit,
                            double=simulate(p,CUT,fee=.0005).sharpe,
                            delayed=simulate(p,CUT,delay=1).sharpe,
                            full_p10=w.sharpe.quantile(.1),full_median=w.sharpe.median(),
                            recent_min=recent.sharpe.min(),recent_p10=recent.sharpe.quantile(.1),
                            recent_median=recent.sharpe.median(),min_trades=w.trades.min()))
    df=pd.DataFrame(results).set_index('name')
    for span in [5,10,20]:
        bs=bootstrap(paths,span)
        d=bs-bs[:,:1]
        df[f'delta_low_{span}'],df[f'delta_high_{span}']=np.quantile(d,[.025,.975],axis=0)
        print('Days per block',span,'current 95% interval',np.quantile(bs[:,0],[.025,.975]))
    print(df.iloc[:,:13].round(4).to_string())
    print('SR difference vs current, paired 95% intervals')
    print(df[['delta_low_10','delta_high_10']].round(4))
    df.to_csv(HERE/'comparison.csv',float_format='%.6f')
    rolling=pd.DataFrame(curves)
    rolling.to_csv(HERE/'rolling.csv',float_format='%.6f')
    print('Recent starts',len(rolling.loc['2025':]))
    print('Late-window fraction beating current',rolling.loc['2025':].gt(rolling.Current.loc['2025':],axis=0).mean())
    print('Fixed rule delay sensitivity')
    for prob in [0,.05,.10,.2,.5,1]:
        # A missed tick holds the old position one extra bar. Later ticks
        # immediately recompute the current target, discarding stale intents.
        rng=np.random.default_rng(420)
        sim=[]
        for _ in range(100):
            p=LIVE.copy()
            late=rng.random(len(R))<prob
            p[late]=lag(LIVE)[late]
            sim.append(simulate(p,CUT).sharpe)
        print(prob,np.round(np.quantile(sim,[.1,.5,.9]),4))
    return rolling


def plot(table,rolling):
    with tempfile.TemporaryDirectory() as cache:
        os.environ.setdefault('MPLCONFIGDIR',cache)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import matplotlib.dates as dates
        from matplotlib.ticker import PercentFormatter
        navy,green,red,grey='#173358','#00786d','#bd4829','#6f7f8c'
        plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
                             'axes.edgecolor':'#cbd5dc','text.color':navy,'axes.labelcolor':navy,
                             'xtick.color':grey,'ytick.color':grey,'font.size':10})
        fig,ax=plt.subplots(3,1,figsize=(12,10.5))
        fig.subplots_adjust(top=.89,bottom=.075,left=.085,right=.96,hspace=.53)
        fig.text(.085,.957,'Challenge 10   /   What survived the later years?',size=21,weight='bold')
        fig.text(.085,.925,'Historical replay   •   18,792 hourly bars   •   25 tonnes per lot   •   2.5 bp per side',size=11)
        for a in ax:
            a.set_axisbelow(True)
            a.grid(axis='y',color='#e2e8ec')
            a.axhline(0,color=grey,lw=.8)
        a=ax[0]
        a.set_title('Gross move after a headline, counted once per tradable bar',loc='left',weight='bold')
        a.set_ylabel('Basis points')
        a.set_ylim(-18,58)
        a.bar(np.arange(12)-.19,table.Energy,.38,color=green,label='Positive energy, 1 bar')
        a.bar(np.arange(12)+.19,table.Inventory,.38,color=red,label='Negative intraday inventory, 3 bars')
        a.axhline(5,color=navy,lw=1,ls='--',label='Round trip, approximately 5 bp')
        a.set_xticks(np.arange(12),[f'{i//2} H{i%2+1}' for i in table.index],fontsize=9)
        a.legend(frameon=False,loc='upper right',ncol=3,fontsize=9)
        a=ax[1]
        a.set_title('Net return on $1 million, with no annualisation',loc='left',weight='bold')
        for label,c in [('Streak alone',grey),('Positive energy',green),('Current',navy)]:
            path=simulate(CANDIDATES[label]).returns
            a.plot(T[11::12],np.cumprod(1+path)[11::12]-1,label=label,color=c,lw=1.7)
        a.yaxis.set_major_formatter(PercentFormatter(1))
        a.legend(frameon=False,ncol=3,loc='upper left',fontsize=9)
        a=ax[2]
        a.set_title('Hourly Sharpe for each 170-day start, including flat hours',loc='left',weight='bold')
        for label,c in [('Resized',red),('Baseline',green),('Current',navy)]:
            a.plot(rolling.index,rolling[label],label=label,color=c,lw=1.3)
        a.set_xlabel('Window start date     •     Neighbouring windows overlap and share most of their trades.')
        a.legend(frameon=False,ncol=3,loc='upper left',fontsize=9)
        for a in ax[1:]:
            a.xaxis.set_major_locator(dates.YearLocator())
            a.xaxis.set_major_formatter(dates.DateFormatter('%Y'))
            a.set_xlim(T[0],T[-1])
        fig.savefig(HERE/'diagnostics.png',dpi=150)


if __name__=='__main__':
    np.testing.assert_array_equal(replay(),LIVE)
    table=hypothesis_checks()
    break_scan()
    rolling=compare()
    plot(table,rolling)
