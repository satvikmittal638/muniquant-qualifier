"""Check submitted forensic claims against raw challenge observations."""
from data13 import *
from overlay import base_positions, Strategy
from scipy.stats import t as student
from backtest import replay,history

def corr(a,b):
    return np.corrcoef(a,b)[0,1]

def news():
    raw=pd.read_csv(BASE/'news.csv')
    print('raw news',len(raw),len(N),'aligned')
    print(pd.crosstab(raw.category,raw.sentiment))
    a=E.groupby(['when','tag']).size().unstack().reindex(D.index).fillna(0)
    counts=a.clip(upper=3).apply(pd.Series.value_counts).fillna(0).T
    counts.columns=['none','one','two','three_plus']
    counts['acf1']=a.apply(lambda s:s.autocorr())
    counts['presence_acf1']=(a>0).astype(int).apply(lambda s:s.autocorr())
    counts.to_csv(OUT/'energy_counts.csv')
    print(counts)
    print('exact pattern',((a[['ap','an','pp','pn']]==[1,1,1,0]).all(axis=1)).sum())
    order=E[E.tag.isin(['ap','an'])].sort_values('timestamp').groupby('when').tag.agg(' '.join)
    print(order.value_counts().head())
    roll=[]
    hours=H.timestamp.dt.hour.to_numpy()
    years=H.timestamp.dt.year.to_numpy()
    for a1,b1 in [(2021,2024),(2025,2025),(2026,2026)]:
        m=(years>=a1)&(years<=b1)
        take=(hours==19)&(H.volume_lots.values>=75)&m&np.roll(m,-1)
        roll.append(dict(start=a1,end=b1,n=sum(take),next_bp=R.ravel()[np.flatnonzero(take)+1].mean()))
    pd.DataFrame(roll).to_csv(OUT/'high_volume.csv',index=False)
    rows=[]
    simple=np.expm1(Y/1e4)*1e4
    for label,m in [('2021-24',D.date.dt.year.between(2021,2024)),('2025-26',D.date.dt.year>=2025)]:
        idx=(W==1)&m
        print(label,'08h vs later range',np.quantile(np.corrcoef(R[idx].T)[0,1:],[0,1]))
        print('std kurtosis hourly',R[m].std(),pd.Series(R[m].ravel()).kurt())
        for positive in [False,True]:
            mask=idx&((U.ap>=0)==positive)
            x=simple[mask]
            print(label,positive,len(x),x.mean(),'simple bps',sum(x>0),x.min())
    for y in range(2021,2027):
        m=(D.date.dt.year==y)
        a1=m&(W==1)
        i=np.flatnonzero(a1 & (D.index<len(D)-1))
        x=Y[m]
        print(y,'Tuesday first vs rest',corr(R[a1,0],R[a1,1:].sum(1)))
        rows.append(dict(year=y,change_pct=100*np.expm1(x.sum()/1e4),daily_lag1=corr(x[1:],x[:-1]),
                         tue_wed=corr(Y[i],Y[i+1]),tue_std_bps=Y[a1].std(ddof=1),
                         lag3=corr(pd.Series(Y).rolling(3).sum().shift()[m],x),
                         opening_rest_non_tue=corr(R[m&(W!=1),0],R[m&(W!=1),1:].sum(axis=1))))
    df=pd.DataFrame(rows)
    print(df.round(4))
    df.to_csv(OUT/'years.csv',index=False)

def signal():
    masks={'full':np.ones(len(D),bool),'2025 onward':D.date.dt.year>=2025,'April 9 onward':D.index>=1118,
           '2025Q1':(D.date.dt.year==2025)&(D.date.dt.month<=3),
           '2026':D.date.dt.year==2026,'last 340':D.index>=1226}
    cells=[]
    hourly=[]
    reg=[]
    x=U[['ap','pp','an']].values.clip(0)
    binary=x>=.6
    combos=binary@np.array([4,2,1])
    for name,mask in masks.items():
        m=mask&(W>=2)
        print(name,'score corr',round(corr(S[m],Y[m]),4),'baseline',round(Y[m].mean(),3))
        for i in range(8):
            take=m&(combos==i)
            y=Y[take]
            se=y.std(ddof=1)/np.sqrt(len(y)) if len(y)>1 else np.nan
            avg=y.mean() if len(y) else np.nan
            width=student.ppf(.975,len(y)-1)*se if len(y)>1 else np.nan
            cells.append(dict(period=name,bits=f'{i:03b}',days=len(y),mean=avg,t=avg/se,
                              lower=avg-width,upper=avg+width,positive=sum(y>0)))
        for score in range(-1,3):
            q=R[m&(S==score)]
            if len(q):
                hourly.append(dict(period=name,score=score,n=len(q),**dict(zip(map(str,range(8,20)),q.mean(axis=0)))))
        for spec in ['binary','joint']:
            z=np.c_[np.ones(m.sum()),binary[m]]
            names=['const','ap','pp','an']
            if spec=='joint':
                z=np.c_[z,x[m]]
                names+=['ap_lin','pp_lin','an_lin']
            inv=np.linalg.pinv(z.T@z)
            b=inv@z.T@Y[m]
            e=Y[m]-z@b
            se=np.sqrt(inv.diagonal()*(e@e)/(len(e)-len(b)))
            # Week-clustered sandwich standard error with finite-sample factor.
            g=pd.DataFrame(z*e[:,None]).groupby(((D.index[m]-1)//5)).sum().values
            fac=len(g)/(len(g)-1)*(len(e)-1)/(len(e)-len(b))
            cluster=np.sqrt(np.diag(inv@(g.T@g)@inv)*fac)
            for label,coef,t,ct in zip(names,b,b/se,b/cluster):
                reg.append(dict(period=name,spec=spec,variable=label,bps=coef,t=t,week_cluster_t=ct))
    for arr,file in [(cells,'cells'),(hourly,'hourly_means'),(reg,'regression')]:
        df=pd.DataFrame(arr)
        print(df[df.period=='April 9 onward'].round(3).to_string(index=False))
        df.to_csv(OUT/f'{file}.csv',index=False)
    m=(D.index>=1118)&(W>=2)
    cuts=[.0,.2,.4,.5,.6,.65,.7,.8,1.01]
    bins=[]
    for key in ['ap','pp','an']:
        for left,right in zip(cuts,cuts[1:]):
            z=Y[m&(U[key]>=left)&(U[key]<right)]
            bins.append(dict(key=key,left=left,right=right,n=len(z),mean=z.mean(),se=z.std(ddof=1)/np.sqrt(len(z))))
    pd.DataFrame(bins).to_csv(OUT/'bins.csv',index=False)
    for k,g in N.groupby('category'):
        a=g.groupby(['available','tag']).strength.max().unstack().reindex(D.index).fillna(-1)
        s=(a.ap>=.6).astype(int)+(a.pp>=.6).astype(int)-(a.an>=.6).astype(int)
        print(k,round(corr(s[m],Y[m]),4))
    print('weekday IC', [round(corr(Y[take],S[take]),3) for w in range(5) if (take:=(D.index>=1118)&(W==w)).any()])
    print('full',metrics(P,0))
    print('lowest equity trough',D.date.iloc[np.argmin((P*(D.close-D.open)-abs(np.diff(P,prepend=0))*D.open*.00025).cumsum())])

def variants():
    rows=[]
    data=history()
    for offset in FOLDS:
        ref=replay(data,offset)
        a=slice(offset,offset+170)
        base,old=base_positions(offset)
        core=P[a]
        adj=core.copy()
        adj[(U.iloc[a,:3].values>=.6).all(axis=1)]=0
        for name,p in [('primary',core),('no triple',adj),('short two',core.clip(-2)),
                       ('both',adj.clip(-2)),('long',core.clip(0)),('short',core.clip(max=0)),
                       ('always short',-1*(W[a]>=2)),('symmetric',S.values[a]*(W[a]>=2)),
                       ('bot',base),('keep Thu Fri',np.where(W[a]>=3,core,base)),
                       ('without detector',core)]:
            r=metrics(p,offset)
            if name=='bot':
                assert np.allclose([r[k] for k in ('net_pct','trades','hourly_sr','dd_pct','cost_usd')],
                                   [ref[k] for k in ('return_pct','trades','hourly_sharpe','max_dd_pct','fees')])
            rows.append(dict(start=offset,rule=name,**r))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'variants.csv',index=False)
    print(df.pivot(index='start',columns='rule',values='hourly_sr').round(4).to_string())

def detector():
    rng=np.random.default_rng(1331)
    rows=[]
    # Without a published simulation design, vary signal frequency and noise.
    for prob in [.2,27/103]:
        for sigma in [120,150,200]:
            for strength in [0,1]:
                mu=np.where(rng.random((50000,34))<prob,336.,-84.)
                actual=strength*mu+sigma*rng.standard_normal(mu.shape)
                llr=np.clip(mu*(actual-mu/2)/150**2,-6,6).cumsum(1)
                hit=llr[:,1:]>=4
                ok=hit.any(axis=1)
                rows.append(dict(absent=prob,noise=sigma,signal=strength,trigger_pct=100*ok.mean(),
                                 median_detection_tuesday=np.median(hit[ok].argmax(1)+2)))
    # Sample blocks of four successive historical Tuesday pairs, preserving actual tails.
    for name,mask in [('early',D.date.dt.year.between(2021,2024)),('late',D.date.dt.year>=2025)]:
        m=mask&(W==1)
        mu=np.where(U.ap[m]<0,336.,-84.)
        lr=np.clip(mu*(Y[m]-mu/2)/150**2,-6,6)
        ix=(rng.integers(len(lr),size=(50000,9,1))+np.arange(4))%len(lr)
        hit=lr[ix.reshape(50000,-1)[:,:34]].cumsum(1)[:,1:]>=4
        ok=hit.any(axis=1)
        rows.append(dict(absent=(mu>0).mean(),noise=name,signal='observed',trigger_pct=100*ok.mean(),
                         median_detection_tuesday=np.median(hit[ok].argmax(1)+2) if ok.any() else np.nan))
    df=pd.DataFrame(rows)
    print(df.round(4))
    df.to_csv(OUT/'detector.csv',index=False)

if __name__=='__main__':
    news()
    signal()
    variants()
    detector()
