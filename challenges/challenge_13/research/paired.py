"""Paired sampling uncertainty for incremental Sharpe over the final 340 days.
Resample contiguous four-week blocks jointly across strategies. Compare
the same observed returns and fees, without inventing trades at bootstrap joins.
"""
from intraday import *
from technical import technicals

def evaluate_pairs():
    start=len(D)-340
    original=np.repeat(P[start:,None],12,axis=1)
    variant=original.copy()
    variant[(U.iloc[start:,:3].values>=.6).all(1)]=0
    options={'base':original,'2 lots':original.clip(-2),'skip triple':variant,'both':variant.clip(-2)}
    targets=['open 0.65 hold 6','negative 3 hold 3','supply 18','3d reversal','4d reversal','xover 0.0','xover vol 3.0']
    for name,path in [*signals(),*technicals()]:
        if name in targets:
            options['add '+name]=np.clip(original+path[start:],-3,2)
    # Use exactly the original, continuous daily schedule for each tested path.
    # The technical candidates evaluated above reset state on block boundaries.
    def returns(p):
        lots=p.ravel().copy()
        lots[0]=0
        op=H.open.values[12*start:];cl=H.close.values[12*start:]
        profit=25*(lots*(cl-op)-abs(np.diff(lots,prepend=0))*op*.00025)
        profit[-1]-=25*abs(lots[-1])*cl[-1]*.00025
        eq=1e6+profit.cumsum()-profit
        y=profit/eq
        assert np.isclose(metrics(p,start)['hourly_sr'],y.mean()/y.std())
        return y.reshape(68,60)
    rng=np.random.default_rng(513)
    ix=(rng.integers(0,68,size=(10000,17,1))+np.arange(4))%68
    ix=ix.reshape(-1,68)
    results=[]
    for name,p in options.items():
        a=returns(p)
        sim=a.mean(1)[ix].mean(1)
        sr=sim/np.sqrt((a**2).mean(1)[ix].mean(1)-sim**2)
        actual=a.mean()/a.std()
        if name=='base':
            ref=sr
            benchmark=actual
        low,high=np.percentile(sr-ref,[2.5,97.5])
        results.append(dict(test=name,sr=actual,change=actual-benchmark,low=low,high=high))
    df=pd.DataFrame(results)
    print(df.round(5).to_string(index=False))
    df.to_csv(OUT/'paired.csv',index=False)

def moving():
    # Challenge 13 starts on Monday. Test every available Monday start.
    selected=['open 0.65 hold 6','negative 3 hold 3','supply 18','3d reversal','4d reversal']
    paths={name:p for name,p in signals() if name in selected}
    table=[]
    for start in range(1,1397,5):
        idx=slice(start,start+170)
        bot,old=base_positions(start)
        base=np.repeat(bot[:,None],12,axis=1)
        for name,p in [('bot',base),('energy',P[idx])]+[(n,np.where(old[:,None],base,np.clip(base+x[idx],-3,2))) for n,x in paths.items()]:
            table.append(dict(start=start,date=D.date[start].date(),test=name,**metrics(p,start)))
    df=pd.DataFrame(table)
    print(df.groupby('test').agg({'hourly_sr':['min','median','max'],'dd_pct':'max','trades':'min'}).round(4))
    print(df[df.start>=1048].groupby('test').agg({'hourly_sr':['min','median','max'],'dd_pct':'max','trades':'min'}).round(4))
    df.to_csv(OUT/'moving.csv',index=False)
if __name__=='__main__':
    evaluate_pairs()
    moving()
