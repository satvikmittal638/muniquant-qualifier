"""Timing-safe repeat and slow news tests. Use longer blocks when labels overlap."""
from audit import *
from scipy.stats import f as fdist


def repeat():
    rows=[]
    fam=Family()
    conditional=Family()
    for name,g in N.groupby(['category','sentiment','window']):
        count=np.bincount(g.i,minlength=L)
        sofar=count.reshape(-1,12).cumsum(1).ravel()
        repeat=(count>0)&(sofar>=2)
        first=(count>0)&(sofar==1)
        # For overnight co-releases the position can only be taken once at the opening.
        for k in (1,3,12):
            valid=I+k<=L
            r=repeat&valid
            s=first&valid
            y=forward(Y,k)
            tag=f'{name} h{k}'
            fam.add(tag,r*y)
            if not r.any():
                rows.append([tag,0,np.nan,np.nan,np.nan,np.nan])
                continue
            contrast=r/r.sum()-s/max(1,s.sum())
            if r.sum()>=20 and s.sum()>=20:
                conditional.add(tag,contrast*(y-y[r|s].mean()))
            a,b=y[r],y[s]
            se=np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)) if len(a)>1 else np.nan
            rows.append([tag,len(a),a.mean(),edge(a)[1] if len(a)>1 else np.nan,
                         a.mean()-b.mean(),(a.mean()-b.mean())/se])
    raw=pd.DataFrame(rows,columns=['group','n','mean','t','diff','diff_t'])
    raw.to_csv(ROOT/'repetitions.csv',index=False)
    print('tested, no repeats, t above 2.5',len(raw),sum(raw.n==0),sum(abs(raw.t)>2.5))
    print(raw.loc[raw.n>=20].sort_values('t',key=abs,ascending=False).head(4).round(2).to_string(index=False))
    fam.test('repeat_raw')
    conditional.test('repeat_conditional')
    counts=pd.read_csv(ROOT/'dispersion.csv')
    sparse=counts[(counts['repeat']==0)&(counts.group!='candidate')]
    small=Family()
    for row in sparse.itertuples():
        sig=flags(row.category,row.window,row.sentiment)&(weekday==row.weekday)
        for k in (1,3,12):
            small.add(f'{row.category} {row.window} {row.sentiment} {row.weekday} {k}',sig*forward(Y,k))
    small.test('sparse_news')


def slow():
    d=Y.reshape(-1,12).sum(1)
    y=D.date.dt.year.values
    t=2*np.pi*D.date.dt.dayofyear.to_numpy()/365.25
    X=np.column_stack((np.ones(len(d)),np.sin(t),np.cos(t),np.sin(2*t),np.cos(2*t)))
    for sub in (y>=2019,y<2024,y>=2024):
        x=X[sub]
        target=d[sub]
        b=np.linalg.lstsq(x,target,rcond=None)[0]
        err=target-x@b
        f=(target.var()/err.var()-1)*(len(err)-5)/4
        print('seasonality',len(err),f,fdist.sf(f,4,len(err)-5))
    tests=[]
    for name,g in N.groupby(['category','sentiment']):
        count=np.bincount(g.i//12,minlength=len(d))
        for k in [5,10,20,40]:
            # News counted through yesterday. Return from today's open for the next k days.
            value=shift(count)
            target=forward(d,k)
            mask=np.arange(len(d))+k<=len(d)
            v=(value-value[mask].mean())*mask*(target-target[mask].mean())
            blocks=np.bincount(np.arange(len(d))//80,weights=v)
            tests.append((name,k,blocks/np.linalg.norm(blocks)))
    z=np.stack([row[2] for row in tests])
    best=abs(z.sum(1)).argmax()
    rng=np.random.default_rng(14007)
    high=abs(rng.choice([-1.,1.],(9999,z.shape[1]))@z.T).max(1)
    print('slow news',len(z),tests[best][:2],z[best].sum(),
          'family p',(1+sum(high>=abs(z[best].sum())))/10000)


if __name__=='__main__':
    repeat()
    slow()
