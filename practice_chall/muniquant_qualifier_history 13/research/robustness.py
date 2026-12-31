"""Stability, dependence, event timing, stress tests and conditional intervals."""
from data13 import *

def core(cut=.60,mask=28,weights=(-3,0,1,2)):
    s=(U.ap>=cut).astype(int)+(U.pp>=cut).astype(int)-(U.an>=cut).astype(int)
    return np.array(weights)[s+1]*((mask>>W)&1)

def stream_pnl(p,start,cost=.00025):
    lots=np.repeat(p,12)
    op=H.open.to_numpy()[start*12:]
    close=H.close.to_numpy()[start*12:]
    a=25*(lots*(close-op)-abs(np.diff(lots,prepend=0))*op*cost)
    a[-1]-=abs(lots[-1])*close[-1]*cost*25
    return a

def interval(p,start,seed=13):
    pnl=stream_pnl(p,start).reshape(-1,60)
    # Four-week circular blocks. Friday is always flat after settlement.
    # Attribute Monday opening fees from Friday exits to the previous week.
    exits=abs(p[4::5][:-1])*D.open.to_numpy()[start+5::5]*.00025*25
    pnl[:-1,-1]-=exits
    pnl[1:,0]+=exits
    rng=np.random.default_rng(seed)
    weeks=len(pnl)
    draws=(rng.integers(0,weeks,(10000,(weeks+3)//4,1))+np.arange(4))%weeks
    draws=draws.reshape(len(draws),-1)[:,:weeks]
    sums=pnl.sum(1)
    sample=sums[draws].sum(1)/1e4
    return np.percentile(sample,[2.5,50,97.5]),sums

def breakpoint(x):
    # Approximate the date at which the conditional relation changes.
    # Normalize each day using only prior realized volatility.
    v=np.clip(pd.Series(V).rolling(15).mean().shift().fillna(130),90,220).to_numpy()
    x=np.asarray(x,dtype=float)
    def gain(a,b):
        return (x[a:b]@(Y[a:b]/v[a:b]))**2/max(1,x[a:b]@x[a:b])
    points=np.arange(170,len(Y)-169,5)
    scores=np.array([gain(0,i)+gain(i,len(Y)) for i in points])
    return points[scores.argmax()]

def evaluate():
    assert np.array_equal(core(),P)
    pd.DataFrame([dict(days=d,**metrics(P[-d:],len(D)-d))
                  for d in (170,260,340,450,520)]).to_csv(OUT/'window_returns.csv',index=False)
    rows=[];curves=[];contrib=[]
    for start in [1116,1226,1396]:
        seg=slice(start,None)
        variants={'original':P,'short only':np.minimum(P,0),'long only':np.maximum(P,0),
                  'equal lots':np.sign(P),'linear':S.values*(W>=2),'all weekdays':core(mask=31),
                  'without Wed':core(mask=24),'without Thu':core(mask=20),'without Fri':core(mask=12),
                  'without pre-open':np.array([-3,0,1])[(U.ap>=.6).astype(int)-(U.an>=.6).astype(int)+1]*(W>=2),
                  'strongest':np.sign(U[['ap','pp']].max(axis=1)-U.an).to_numpy().astype(int)*(W>=2),
                  'yesterday signal':np.roll(P,1),'previous week':np.roll(P,5)}
        for name,p in variants.items():
            exposure=np.repeat(p[seg],12)
            exposure[0]=0
            rows.append(dict(start=start,test=name,**metrics(exposure.reshape(-1,12),start)))
        for k in [1,2,3]:
            rows.append(dict(start=start,test=f'delay {k}',**metrics(P[seg],start,delay=k)))
        for k in [5,10,20]:
            rows.append(dict(start=start,test=f'{k} bps each side',**metrics(P[seg],start,cost=k/10000)))
        for k in range(30,91):
            curves.append(dict(start=start,cut=k/100,**metrics(core(k/100)[seg],start)))
        for w in [2,3,4]:
            for signal in [-1,0,1,2]:
                sub=Y[(W==w)&(S==signal)&(D.index>=start)]
                contrib.append(dict(start=start,weekday=['Mon','Tue','Wed','Thu','Fri'][w],score=signal,
                                    days=len(sub),mean_bps=sub.mean(),up=(sub>0).sum()))
        ci,weeks=interval(P[seg],start)
        assert np.isclose(weeks.sum()/1e4,metrics(P[seg],start)['net_pct'])
        print(start,'bootstrap',ci.round(3),'weeks profitable',sum(weeks>0),len(weeks),
              'without top 5 weeks',np.sort(weeks)[:-5].sum()/1e4)
        rows.append(dict(start=start,test='drop best 5 weeks',net_pct=np.sort(weeks)[:-5].sum()/1e4))
        for k,t in zip(ci,['2.5','50','97.5']):
            rows.append(dict(start=start,test=f'bootstrap {t}%',net_pct=k))
    df=pd.DataFrame(rows)
    print(df.pivot(index='test',columns='start',values='net_pct').round(3).to_string())
    print(df.query('start==1396')[['test','trades','win_pct','hourly_sr']].dropna().round(3).to_string(index=False))
    df.to_csv(OUT/'stress.csv',index=False)
    pd.DataFrame(curves).to_csv(OUT/'thresholds.csv',index=False)
    pd.DataFrame(contrib).to_csv(OUT/'contribution.csv',index=False)
    for label,p in [('Tuesday',T),('Wed-Fri',P),('signed',S.to_numpy()*(W>=2))]:
        j=breakpoint(p)
        print(label,'best split after',j,'days',D.date[j])
    p=P[-340:]
    for k in [-10,-5,-4,-3,-2,-1,0,1,2,3,4,5,10]:
        # Placebo leads as well as lags, trimming both ends equally.
        a=p[10:-10]*Y[-340+10+k:len(Y)-10+k]
        print('lag',k,round(a.sum()/np.linalg.norm(a),2))
    # Rolling windows are descriptive. They overlap and are not trials.
    rolling=[]
    for j in range(36,1397,5):
        sl=slice(j,j+170)
        rolling.append(dict(end=D.date.iloc[j+169],energy=metrics(P[sl],j)['hourly_sr'],
                            tuesday=metrics(T[sl],j)['hourly_sr']))
    pd.DataFrame(rolling).to_csv(OUT/'rolling.csv',index=False)
if __name__=='__main__':evaluate()
