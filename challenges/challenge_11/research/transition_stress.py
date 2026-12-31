"""Decompose overlay returns and test timing, with a common core sizing path."""
import numpy as np
import pandas as pd
from transitions import (N, BREAK, TEST, CORE, Y, late, event, DATES, HERE,
                         trade, variants, START, price, COST, LOT_T, R, VW)

def dollars(path):
    r=path.ravel()
    return (r*START*np.r_[1.,np.cumprod(1+r[:-1])]).reshape(-1,12)

def sharpe(x):
    return x.mean()/x.std(ddof=1)

def compare():
    examples=['baseline','half instant','half staged','one lot','open staged','fade 19']
    results=[]
    for start,end,period in [(0,BREAK,'early'),(BREAK,N,'recent'),(1048,1309,'2025'),(1309,N,'2026'),
                             (1056,1226,'first170'),(1226,TEST,'mid170'),(TEST,N,'last170')]:
        sizing={}
        base,ref=trade(start,end,sizing=sizing)
        for name in examples:
            normal,m=trade(start,end,**variants[name])
            fixed,f=trade(start,end,sizing=sizing,**variants[name])
            instant,a=trade(start,end,sizing=sizing,**{**variants[name],'clip':40})
            direct=START*(a['net']-ref['net'])
            sizing_pnl=START*(m['net']-f['net'])
            execution=START*(f['net']-a['net'])
            results.append(dict(period=period,rule=name,sr=m['sr'],fixed=f['sr'],
                               direct=direct,staging=execution,sizing=sizing_pnl,total=(m['net']-ref['net'])*START))
            if name=='one lot':
                # Analytical P&L from buying exactly one lot and selling at the close,
                # with adjacent short orders netted at the same price and linear fees.
                dates=np.flatnonzero(event & (np.arange(N)>=start) & (np.arange(N)<end))
                buy=price[np.maximum(12*dates-1,12*start)]
                sell=price[12*dates+11]
                net=LOT_T*((sell-buy)-COST*(sell+buy))
                assert abs(net.sum()-direct)<1.e-5
                print(period,'1 lot immediate',len(net),'wins',sum(net>0),'top 3 removed',round(net.sum()-np.sort(net)[-3:].sum(),2))
    df=pd.DataFrame(results)
    print(df.round(5).to_string(index=False))
    df.to_csv(HERE/'transition_attribution.csv',index=False)
    q=DATES[late].dt.to_period('Q')
    base=trade(BREAK,N)[0]
    records=[]
    pnl=pd.DataFrame({'date':DATES[late]})
    for label in examples[1:]:
        path=trade(BREAK,N,**variants[label])[0]
        pnl[label]=(dollars(path)-dollars(base)).sum(1).cumsum()
        for period in q.unique()[1:]:
            keep=(q!=period).to_numpy()
            records.append(dict(exclude=str(period),rule=label,delta=sharpe(path[keep])-sharpe(base[keep])))
    df=pd.DataFrame(records).pivot(index='exclude',columns='rule',values='delta')
    print('Sharpe change after removing one quarter')
    print(df.round(5).to_string())
    df.to_csv(HERE/'quarter_omissions.csv')
    pnl.to_csv(HERE/'overlay_paths.csv',index=False)

def placebo():
    # Match opportunities by calendar month, optionally with above/below
    # median forecast volatility inside that month. Strata are for inference only.
    rng=np.random.default_rng(141)
    dates=np.flatnonzero(late&~CORE)
    opens=price[12*dates-1]
    closes=price[12*dates+11]
    net=LOT_T*((closes-opens)-COST*(opens+closes))
    month=DATES.iloc[dates].dt.to_period('M')
    vol=VW[dates]
    high=vol>pd.Series(vol).groupby(month.to_numpy()).transform('median').to_numpy()
    assert not event[BREAK]
    for stratify in [False,True]:
        draws=np.zeros(9999)
        groups=month.astype(str).to_numpy()+np.where(high & stratify,'H','L')
        for g in np.unique(groups):
            idx=np.flatnonzero(groups==g)
            k=sum(event[dates[idx]])
            if k:
                selected=rng.permuted(np.broadcast_to(idx,(len(draws),len(idx))),axis=1)[:,:k]
                draws+=net[selected].sum(1)
        actual=net[event[dates]].sum()
        centered=draws-draws.mean()
        p=(1+sum(abs(centered)>=abs(actual-draws.mean())))/(len(draws)+1)
        print('1 lot net, vol matching',stratify,'actual, expected, 2.5/97.5%, p',
              np.round([actual,draws.mean(),*np.quantile(draws,[.025,.975]),p],4))
    for label,mask in [('early',~late),('recent',late),('2025',DATES.dt.year.eq(2025).values),
                       ('2026',DATES.dt.year.eq(2026).values)]:
        idx=mask&event
        # Is the association between the opening move and the rest of the day reliable?
        print(label,'opening positive / nonpositive then later bp',
              [(int(sum(idx&s)),round((Y-R[:,0])[idx&s].mean(),2)) for s in [R[:,0]>0,R[:,0]<=0]])

if __name__=='__main__':
    compare()
    placebo()
