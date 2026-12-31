"""Alternate null: move entire market weeks within local 10-week groups.
Keep the news calendar unchanged. Weekday, local price drift, and each
week's intraday and interday dependence remain intact. The search proxy is
gross sum(position * daily return) divided by its daily root sum of squares.
"""
from selection import *
B2=1999

def main():
    rng=np.random.default_rng(130013)
    output=[]
    # Use the same random keys for the overlapping trailing histories.
    keys=rng.random((104,B2))
    pooled=np.zeros(B2+1)
    for d in LENGTHS:
        wk=d//5
        market=Y[-d:].reshape(wk,5)
        indices=np.empty((wk,B2+1),int)
        indices[:,0]=np.arange(wk)
        for block in np.array_split(np.arange(wk),max(1,round(wk/10))):
            indices[block,1:]=block[keys[-wk:][block].argsort(axis=0)]
        paths=market[indices].transpose(0,2,1).reshape(d,-1).astype(np.float32)
        sq=paths**2
        assert np.allclose(paths[:,0],Y[-d:])
        def values(p):
            a=p.astype(np.float32)
            return np.abs(a@paths)/np.sqrt(np.maximum((a*a)@sq,1e-6))
        observed=values(P[None,-d:])[0]
        best=np.zeros(B2+1)
        def apply(batch):
            p=np.vstack(batch)[:,-d:]
            n=(((p[:,1:]!=0)&(p[:,1:]*p[:,:-1]<=0)).sum(axis=1)+(p[:,0]!=0))
            if (n>=8).any():
                np.maximum(best,values(p[n>=8]).max(axis=0),out=best)
        batch=[]
        for _,_,p in candidates():
            batch.append(p)
            if len(batch)==32:
                apply(batch)
                batch=[]
        if batch: apply(batch)
        pooled=np.maximum(pooled,best)
        output.append(dict(days=d,observed=observed[0],search_best=best[0],
                           fixed_p=(1+sum(observed[1:]>=observed[0]))/(B2+1),
                           family_p=(1+sum(best[1:]>=observed[0]))/(B2+1)))
    for row in output:
        row['all_windows_p']=(1+sum(pooled[1:]>=row['observed']))/(B2+1)
    result=pd.DataFrame(output)
    print(result.round(5).to_string(index=False))
    result.to_csv(OUT/'shuffle.csv',index=False)
if __name__=='__main__':
    main()
