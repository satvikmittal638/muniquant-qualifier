"""Extra diagnostics for challenge 7. Preserve calendar days and reprice equity at each bootstrap draw."""
from cap_review import *
from scipy.stats import norm

def bootstrap_equity(mask, length, n=10000):
    # Both strategies end every day flat. Reprice all nonzero marks and include the zero marks in moments.
    pnls = np.stack([account(pos).reshape(N,12)[mask,5:10] for pos in [v3,v4]],axis=0)
    assert all(np.all(account(pos).reshape(N,12)[:,[0,1,2,3,4,10,11]]==0) for pos in [v3,v4])
    rng=np.random.default_rng(27)
    size=mask.sum()
    out=[]
    for offset in range(0,n,64):
        count=min(64,n-offset)
        starts=rng.integers(size,size=(count,(size+length-1)//length))
        inds=((starts[:,:,None]+np.arange(length))%size).reshape(count,-1)[:,:size]
        inds[~ar[mask][inds]]=-1
        packed=np.full((count,(inds>=0).sum(1).max()),size)
        for row,ix in zip(packed,inds):
            actual=ix[ix>=0]
            row[:len(actual)]=actual
        path=np.pad(pnls,((0,0),(0,1),(0,0)))[:,packed].reshape(2,count,-1)
        ret=path/(1e6+path.cumsum(-1)-path)
        mean=ret.sum(-1)/(size*12)
        std=np.sqrt((ret**2).sum(-1)/(size*12)-mean**2)
        ratios=mean/std*np.sqrt(3024)
        out.extend(ratios[1]-ratios[0])
    return np.quantile(out,[.025,.5,.975])

def interaction(mask, end):
    # Demand's extra effect on late reports relative to the other three publication hours.
    # Add year and publication-hour fixed effects. HC3 sandwich SE is exploratory.
    m=ar&mask
    X=np.column_stack([np.ones(m.sum()),*[pub[m]==k for k in [11,12,13]],
                       *[y[m]==yr for yr in np.unique(y[m])[1:]], demand[m], joint[m]])
    Y=R[m,6:end].sum(1)
    inv=np.linalg.pinv(X)
    coef=inv@Y
    hdiag=np.sum(X*inv.T,axis=1)
    se=np.linalg.norm(inv[-1]*(Y-X@coef)/(1-hdiag))
    print('late x demand interaction bp, HC3 se, p',end+8,coef[-1],se,2*norm.sf(abs(coef[-1])/se))

if __name__=='__main__':
    for m in [alltime,post]:
        print('days',m.sum())
        for end in (8,9):
            interaction(m,end)
        print('joint 2h sd',R[m&joint,6:8].sum(1).std(ddof=1))
        print('joint 3rd hour mean,sd',R[m&joint,8].mean(),R[m&joint,8].std(ddof=1))
        for pos in [current,v3,v4]:
            p=account(pos).reshape(N,12)[m]
            r=p.ravel()/(1e6+p.ravel().cumsum()-p.ravel())
            print('hourly mean / sd, noon net dollar variance',r.mean(),r.std(),p[pub[m]==12].sum(1).var())
            print(replay(pos,m,clip=False))
        print('max 50% target at fixed $1M',np.max(np.floor(.5*v3/5*1e6/(25*op*1.00025))[m.repeat(12)]))
        for length in [5,10,20]:
            print(length,'day blocks, changing-equity 8/4 minus v3',bootstrap_equity(m,length))

def interactions_and_windows():
    from numpy.lib.stride_tricks import sliding_window_view
    tests={}
    v=R[:,6:8].sum(1)
    for cat in news.category.unique():
        for window in ('pre_open','after_close','intraday'):
            for sign in (True,False):
                mask=event(cat,window,sign,0,13 if window=='intraday' else 23)
                if min((ar&mask).sum(),(ar&~mask).sum())<2:
                    continue
                tests[(cat,window,sign)]=ttest_ind(v[ar&mask],v[ar&~mask],equal_var=False).pvalue
    print('Eligible interactions',len(tests),'lowest raw p',sorted(tests.items(),key=lambda i:i[1])[:3])
    for k,pos in options.items():
        p=sliding_window_view(account(pos),2040)[::12]
        r=p/(1e6+p.cumsum(1)-p)
        s=r.mean(1)/r.std(1)*np.sqrt(3024)
        print(k,'min, median, max',s.min(),np.median(s),s.max())
        if k=='v3':
            reference=s
        if k=='8/4':
            print('higher, same, lower',np.mean(s>reference),np.mean(s==reference),np.mean(s<reference))

if __name__=='__main__':
    interactions_and_windows()
