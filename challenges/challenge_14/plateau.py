"""All consecutive lookbacks and a paired, properly sized portfolio comparison."""
from variants import *
from audit import year,shift
from validation import path

def annual(q,first,stop):
    position=q[first:stop].copy()
    position[0]=0
    return path(position,first,stop)['sr']*np.sqrt(3024)

def sessions(pol,case,extra=None):
    r,q=[],[]
    for k in STARTS:
        ret,pos=run(pol,case,k,k+BARS,extra,record=True)
        r.append(ret)
        q.append(pos)
    return np.array(r),np.array(q)

def scores(x):
    return MULT*x.mean(axis=1)/x.std(axis=1)

def boot(x):
    # Draws are paired for all strategies by resetting the random seed.
    weeks=x.reshape(-1,60)
    rng=np.random.default_rng(20261230)
    sample=(rng.integers(340,size=(5000,34,1))+np.arange(10)).reshape(5000,-1)%340
    mean=weeks.mean(1)[sample].mean(1)
    ms=(weeks**2).mean(1)[sample].mean(1)
    return MULT*mean/np.sqrt(ms-mean**2)

def describe(name,r,q,ref):
    s=scores(r)
    diff=boot(r)-boot(ref)
    cnt=(abs(np.diff(q,axis=1,prepend=0))+4)//5
    print(name,'mean, W9, W10, wins vs reference, paired interval, avg orders, adjacent >5, % active',
          np.round([s.mean(),s[-2],s[-1],sum(s>scores(ref)+1e-9),*np.quantile(diff,[.025,.975]),
                    cnt.sum(1).mean(),((cnt[:,:-1]+cnt[:,1:])>5).sum(),100*(q!=0).mean()],4))

def main():
    b=Case()
    case=Case(cap=10,clips=2,delay=True)
    pol=policy(case)
    live=policy(b)
    ref,rq=sessions(live,b)
    base,bq=sessions(pol,case)
    for name,ca in [('deployed',b),('delay',replace(b,delay=True)),('cap10',replace(case,delay=False)),
                    ('cap10 delay',case),('mu proportional',b),('ideal 13',cases()['13 cap ideal'])]:
        r,q=sessions(policy(ca,scale_tuesday=name=='mu proportional'),ca)
        describe(name,r,q,ref)
    rows=[]
    first=np.flatnonzero(year==2021)[0]
    split=np.flatnonzero(year==2024)[0]
    selected=(180,200,225,250,275,300,320,350,400,500)
    for days in range(180,501):
        extra=ou(days)
        row=dict(days=days,annual=annual(extra,0,L),early=annual(extra,first,split),
                 late=annual(extra,split,L),common=annual(extra,500*12,L),
                 n=sum((extra!=0)&(extra!=shift(extra))),active=(extra!=0).mean(),
                 after_warm=(extra[days*12:]!=0).mean())
        for name,ca,table,reference in [('cap10',case,pol,base),('cap5',b,live,ref)]:
            r,q=sessions(table,ca,extra)
            s=scores(r)
            row.update({name+'_mean':s.mean(),name+'_gain':s.mean()-scores(reference).mean(),
                        name+'_wins':sum(s>scores(reference)+1.e-9),name+'_min':s.min(),
                        name+'_W9':s[-2],name+'_W10':s[-1]})
            if name=='cap10' and days in selected:
                describe('cap10 +1 '+str(days),r,q,reference)
                if days in (250,400):
                    describe('cap10 +2 '+str(days),*sessions(pol,case,extra*2),reference)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'plateau.csv',index=False)
    print(df[df.days.isin(selected)].round(3).to_string(index=False))
    for k in (180,200,225):
        sel=df[df.days>=k]
        print('min and max from',k,sel.agg(['min','max']).T.round(4).to_string())
        print('counts cap5 gain, cap10 gain, cap10 worst improved, cap10 gain+worst improved',
              (sel.cap5_gain>0).sum(),(sel.cap10_gain>0).sum(),(sel.cap10_min>scores(base).min()).sum(),
              ((sel.cap10_gain>0)&(sel.cap10_min>scores(base).min())).sum())
    # Treat the whole group as correlated estimates. Compare mean pairwise position correlations.
    x=np.stack([ou(j)[500*12::12] for j in range(180,501)])
    cc=np.corrcoef(x)
    print('Median correlation of positions',np.median(cc[np.triu_indices(len(cc),1)]))

if __name__=='__main__':
    main()
