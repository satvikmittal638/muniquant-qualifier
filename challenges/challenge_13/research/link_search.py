"""Validate the fourth note's Mon/Tue and bullish-day filters.
Recompute returns, daily standard deviations and prior moves for each path.
"""
from links import *
NOBS=(2,3,4,5,6,8,10)
CUTOFF=(0,.25,.5,.75,1.,1.25,1.5)
SIGMA=(10,15,20,30,40,60)

def test_null():
    rng=np.random.default_rng(321)
    records=[]
    for step in range(40):
        path=Y[None,:]*rng.choice([-1,1],size=(100,len(Y)))
        if step==0:path[0]=Y
        cs=np.c_[np.zeros(len(path)),path.cumsum(1)]
        vs=np.c_[np.zeros(len(path)),(path**2).cumsum(1)]
        # Use last 1,500 days, so all lags are available. First day Monday.
        def prior_sums(n):
            return cs[:,-1501:-1]-cs[:,-1501-n:-1-n]
        hi=np.zeros(len(path));hm=np.zeros(len(path));fixed=np.zeros(len(path))
        local=np.zeros(len(path));local_max=np.zeros(len(path))
        masks=((np.arange(1,32)[:,None]>>np.arange(5))&1).astype(float)
        for v in SIGMA:
            sd=np.sqrt(np.maximum((vs[:,-1501:-1]-vs[:,-1501-v:-1-v]-prior_sums(v)**2/v)/(v-1),0))
            for n in NOBS:
                trend=prior_sums(n)
                z=trend/(sd*np.sqrt(n))
                for cut in CUTOFF:
                    days=(-np.sign(z)*(abs(z)>cut)*path[:,-1500:]).reshape(len(path),300,5)
                    t=days.sum(1)@masks.T/np.sqrt(np.maximum((days**2).sum(1)@masks.T,1e-8))
                    val=days[:,-104:,:2].reshape(len(path),-1)
                    small=val.sum(1)/np.maximum(np.linalg.norm(val,axis=1),1e-8)
                    if v==20 and n==3 and cut==.75:
                        fixed=t[:,2].copy()
                        local=small.copy()
                    hi=np.maximum(hi,abs(t).max(axis=1))
                    hm=np.maximum(hm,abs(t[:,2]))
                    local_max=np.maximum(local_max,abs(small))
        records.append(pd.DataFrame(dict(fixed=fixed,mt_max=hm,any_max=hi,late=local,late_mt_max=local_max)))
    out=pd.concat(records,ignore_index=True)
    for label,col in [('fixed','fixed'),('fixed','mt_max'),('fixed','any_max'),('late','late'),('late','late_mt_max')]:
        print(label,col,out[label][0],np.mean(abs(out[col])>=abs(out[label][0])))
    out.to_csv(OUT/'links_null.csv',index=False)

def summary():
    # Independently consider the additions with previous parameters fixed.
    # Compare the range of nearby choices without selecting on a test period.
    data=[]
    for v in SIGMA:
        for n in NOBS:
            for k in CUTOFF:
                q=mt(n,k,v)
                for i in FOLDS:
                    sl=slice(i,i+170)
                    r=metrics(q[sl],i)
                    d=metrics((q+A)[sl],i)
                    data.append(dict(n=n,cut=k,v=v,start=i,combo=d['hourly_sr'],**r))
    t=pd.DataFrame(data)
    t.to_csv(OUT/'links_grid.csv',index=False)
    # Causal selection in the grid based on the mean score from preceding two
    # blocks. A stand-alone candidate must qualify in both training blocks.
    sr=t.pivot(index=['n','cut','v'],columns='start',values='hourly_sr')
    nt=t.pivot(index=['n','cut','v'],columns='start',values='trades')
    srs=sr.where(nt>=8)
    print('nearby net profitable fraction')
    near=srs.loc[[(n,k,v) for n in (2,3,4,5) for k in (.5,.75,1.) for v in (15,20,30)]]
    print((near>0).mean().round(3))
    print('qualified and positive in latest three',((near[FOLDS[-3:]]>0).sum(axis=1)==3).sum(),len(near))
    selected=[]
    for idx,i in enumerate(FOLDS[2:]):
        scores=srs.iloc[:,idx:idx+2].mean(axis=1,skipna=False)
        choice=scores.idxmax()
        n,k,v=choice
        sl=slice(i,i+170)
        r=metrics(mt(n,k,v)[sl],i)
        selected.append(dict(start=i,n=n,cut=k,v=v,train_sr=scores.max(),median_sr=srs[i].median(),**r))
    df=pd.DataFrame(selected)
    print(df[['start','n','cut','v','train_sr','median_sr','hourly_sr','trades','net_pct']].round(4))
    df.to_csv(OUT/'links_forward.csv',index=False)

def stop_test():
    # At the decision time the morning has ended, so the next opening
    # belongs to the first intraday bar we may change. Exit only.
    rows=[]
    for start,end in [(1118,1309),(1309,1566),(1118,1566),(1048,1566)]:
        p=P[start:end]
        for n in (3,4,5,6,7):
            morning=R[start:end,:n].sum(1)*np.sign(p)
            for cut in (0,40,80):
                variants={'hold':np.ones_like(p),'stop':morning>=-cut,'take':morning<=cut}
                for name,keep in variants.items():
                    pos=np.repeat(p[:,None],12,axis=1)
                    pos[:,n:]*=keep[:,None]
                    rows.append(dict(start=start,end=end,hour=8+n,cut=cut,rule=name,**metrics(pos,start)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'links_exits.csv',index=False)
    print(df.query('start==1118 and end==1566 and hour==13')[['rule','cut','net_pct','hourly_sr']].round(4))

if __name__=='__main__':
    summary()
    stop_test()
    test_null()
