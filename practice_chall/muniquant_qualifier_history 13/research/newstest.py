"""Assess the extras from the notes after removing ordinary hour/weekday
means and energy exposure. Permute whole news weeks within each quarter
of 13 weeks. Price triggers and realized future returns stay paired.
"""
from intraday import *

def hypotheses():
    for sentiment in [1,-1]:
        for gname,g in [('all',N),('other',other),('energy',E)]:
            n=news_bar(g[g.sign==sentiment],'sign','size')
            for look in [1,2,3,6]:
                number=bsum(n,look)
                for cut in [1,2,3,4]:
                    test=(number>=cut)&(hour>=9)
                    for length in [1,3,6]:
                        yield f'burst {gname} {sentiment} {look} {cut} {length}','fixed',hold(test,length)
    for cat,g in [('other',other),('energy',E),('all',N)]:
        for sign in [-1,0,1]:
            s=news_bar(g[g.sign==sign] if sign else g,'strength','max')
            for cut in [.1,.3,.4,.5,.55,.6,.65,.7,.75,.8,.85]:
                for h in [1,3,6,9,11]:
                    x=np.zeros_like(R)
                    x[:,1:h+1]=(s[:,:1]>=cut)
                    yield f'opening {cat} {sign} {cut} {h}','direction',x
                    yield f'opening_linear {cat} {sign} {cut} {h}','linear',x
    for cat,g in N.groupby('category'):
        for sign in [-1,1]:
            e=g[(g.sign==sign)&(g.window=='intraday')]
            for hour_id in range(10,20):
                q=e[e.tradable_from_bar.dt.hour<=hour_id]
                for how in ('count','sum'):
                    path=np.zeros_like(R)
                    value=q.groupby('when').signed.agg(how).reindex(D.index,fill_value=0).values
                    path[:,hour_id-8:]=value[:,None]
                    yield f'late {cat} {sign} {how} {hour_id}','fixed',path
        for hour_id in range(10,20):
            g2=g[(g.window=='intraday')&(g.tradable_from_bar.dt.hour<=hour_id)]
            value=g2.groupby('when').signed.sum().reindex(D.index,fill_value=0).values
            for how,x in [('sum',value),('sign',np.sign(value))]:
                path=np.zeros_like(R)
                path[:,hour_id-8:]=-x[:,None]
                yield f'contrarian {cat} {how} {hour_id}','fixed',path

def test():
    # 3,999 joint null markets plus the original. All use the last 520 days.
    meta=list(hypotheses())
    rng=np.random.default_rng(9371)
    ix=rng.random((3999,8,13)).argsort(axis=2)+13*np.arange(8)[None,:,None]
    ix=np.vstack([np.arange(104),ix.reshape(-1,104)])
    names=[];values=[]
    for mode in ['fixed','direction','linear']:
        spec=[(n,p) for n,m,p in meta if m==mode]
        x=np.array([p[-520:] for n,p in spec],np.float32).reshape(len(spec),104,60)
        names.extend(n for n,p in spec)
        # Remove calendar-cell means within each quarter including opening-only
        # continuation and energy exposure. Permuting residual covariances
        # tests for a news interaction given the observed price path.
        z=R[-520:].copy()
        for i in range(0,520,65):
            for w in range(5):
                sl=slice(i+w,i+65,5)
                a=np.c_[np.ones(13),P[-520:][sl]]
                z[sl]-=a@np.linalg.lstsq(a,z[sl],rcond=None)[0]
        if mode=='direction':z*=np.sign(R[-520:,:1])
        if mode=='linear':z*=R[-520:,:1]/40
        z=z.reshape(8,13,60)
        z=(z-z.mean(axis=1,keepdims=True)).reshape(104,60)
        # Product summed in each 13-week stratum for each permutation.
        chunks=[]
        for j in range(0,104,13):
            g=x[:,j:j+13]
            a=z[ix[:,j:j+13]].reshape(len(ix),-1).astype('f')
            chunks.append(g.reshape(len(g),-1)@a.T)
        scores=np.stack(chunks,axis=1)
        values.append(np.stack([scores[:,-k:].sum(1) for k in [4,6,8]],axis=1))
    a=np.vstack(values).astype(float)
    std=a.std(axis=-1,keepdims=True)
    t=np.abs(np.divide(a,std,out=np.zeros_like(a),where=std>1e-5))
    mx=t.max(axis=(0,1))
    rows=[]
    for i,key in enumerate(names):
        for j,d in enumerate((260,390,520)):
            val=t[i,j,0]
            rows.append(dict(rule=key,days=d,z=val*np.sign(a[i,j,0]),fixed_p=np.mean(t[i,j]>=val),
                             joint_p=np.mean(mx>=val)))
    df=pd.DataFrame(rows).sort_values('joint_p')
    print(len(names),df.head(7).round(5).to_string(index=False))
    print(df[df.rule.isin(['opening other 0 0.65 6','opening_linear other 0 0.65 6',
                                  'burst all -1 3 3 3','contrarian SUPPLY_DISRUPTION sum 18'])].round(4).to_string(index=False))
    df.to_csv(OUT/'extra_tests.csv',index=False)
if __name__=='__main__':test()
