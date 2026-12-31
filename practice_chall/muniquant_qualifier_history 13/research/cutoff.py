"""Randomize calendar weeks locally and repeat the cutoff search, incl. weekday
masks, threshold and both polarities. The first 1,560 days used start Monday.
"""
from data13 import *
B=3999
MIN=60
CUT=np.arange(30,86,5)/100

def scan():
    # Use the final 312 full weeks (Monday through Friday).
    assert np.all(W[-1560:].reshape(-1,5)==np.arange(5))
    rng=np.random.default_rng(130123)
    draws=rng.random((B,24,13)).argsort(axis=-1)+13*np.arange(24)[None,:,None]
    ix=np.vstack((np.arange(312),draws.reshape(B,312)))
    v=Y[-1560:].reshape(-1,5)
    flags=U.to_numpy()[-1560:,:3,None]>=CUT
    signal=(flags[:,0].astype(int)+flags[:,1]-flags[:,2])
    # Pearson slope t, using unweighted energy score. At least 60 days per tail.
    peak=np.zeros((32,len(CUT),B+1))
    records=[]
    for mask in [28]+[i for i in range(1,32) if i!=28]:
        take=np.flatnonzero((mask>>np.arange(5))&1)
        y=v[:,take][ix].reshape(B+1,-1)[:,::-1]
        n=np.arange(1,y.shape[1]+1)
        sy=y.cumsum(axis=1)
        vy=n*(y*y).cumsum(axis=1)-sy**2
        for j,cut in enumerate(CUT):
            x=signal[:,j].reshape(-1,5)[:,take].ravel()[::-1]
            sx=x.cumsum()
            vx=n*(x*x).cumsum()-sx**2
            # Compare the absolute slope in both directions jointly.
            cov=n*(y*x).cumsum(axis=1)-sx*sy
            sq=cov*cov
            tsq=sq*(n-2)/np.maximum(vx*vy-sq,1e-8)
            tsq[:,(n<MIN)|(vx<=0)]=0
            peak[mask,j]=np.sqrt(tsq.max(axis=1))
            k=tsq[0].argmax()
            days=D.date.iloc[-1560:][(mask>>W[-1560:]&1).astype(bool)]
            records.append(dict(mask=mask,cut=cut,first=days.iloc[-k-1].date(),
                                n=k+1,t=np.sign(cov[0,k])*peak[mask,j,0]))
        if mask==28 or mask%5==0:print('done',mask,flush=True)
    exact=peak[28,list(CUT).index(.6)]
    best=peak.max(axis=(0,1))
    print('fixed cutoff scan',exact[0],np.mean(exact>=exact[0]),'pooled',np.mean(best>=exact[0]))
    print('best overall',best[0],np.mean(best>=best[0]))
    table=pd.DataFrame(records)
    table['p_joint']=[(1+sum(best[1:]>=abs(t)))/(B+1) for t in table.t]
    table.to_csv(OUT/'cutoff.csv',index=False)
    pd.DataFrame(dict(fixed=exact,joint=best)).to_csv(OUT/'cutoff_null.csv',index=False)
if __name__=='__main__':scan()
