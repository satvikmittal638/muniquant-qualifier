"""Whole-week sign randomization. Every placebo repeats the search.

The statistic is sum of weekly gross log P&L proxies divided by their L2
norm. A common +/- sign multiplies each whole week for every candidate.
This preserves within-week co-movement and cross-strategy correlation.
"""
from itertools import product
from data13 import *
B=3999
LENGTHS=(170,260,340,450,520)
seed=132026

def ideas():
    # Same signal family with different group subsets, directions and sizing.
    for cut in np.arange(10,91,5)/100:
        flags=(U.to_numpy()[:,:4]>=cut).astype(int)
        for coefs in product((-1,0,1),repeat=3):
            if next((k for k in coefs if k),0)!=1:
                continue  # absolute statistic already includes opposite direction
            yield f"{cut:.2f} {coefs}",flags[:,:3]@coefs
        yield f"{cut:.2f} all signed",flags@np.array([1,1,-1,-1])
        yield f"{cut:.2f} prior intraday",(U.ip>=cut).astype(int).values
        yield f"{cut:.2f} all energy", (U.values>=cut).astype(int)@np.array([1,1,-1,-1,1,-1])
        for name,g in N[(N.strength>=cut)&(N.window!='intraday')].groupby('category'):
            if name=='ENERGY_COSTS':continue
            yield f"{cut:.2f} {name}",g.groupby('available').sign.sum().reindex(D.index,fill_value=0).to_numpy()

def size(score,variant):
    if variant=='linear':return score
    if variant=='short3':return np.where(score<0,-3,score)
    if variant=='long3':return np.where(score>0,3,score)
    if variant=='equal':return np.sign(score)
    if variant=='short':return -1*(score<0)
    if variant=='long':return 1*(score>0)
    raise ValueError(variant)

def candidates():
    masks=((np.arange(1,32)[:,None] >> W)&1).astype(np.int8)
    seen=set()
    for name,s in ideas():
        for label in ('linear','short3','long3','equal','short','long'):
            # Collapse exactly identical directions and scalar multiples.
            raw=size(s,label).astype(np.int8)
            n=abs(raw).max()
            if not n: continue
            norm=(raw*6//n).tobytes()
            if norm in seen:continue
            seen.add(norm)
            yield name,label,raw*masks

def evaluate():
    rng=np.random.default_rng(seed)
    signs=rng.choice(np.array([-1,1],np.float32),size=(104,B+1))
    signs[:,0]=1
    mx=np.zeros((len(LENGTHS),B+1),dtype='float32')
    counts=np.zeros(len(LENGTHS),int)
    fixed=[]
    for j,d in enumerate(LENGTHS):
        a=(Y[-d:]*P[-d:]).reshape(-1,5).sum(axis=1)
        stat=abs((a/np.linalg.norm(a))@signs[-d//5:])
        fixed.append(stat)
    def process(rows):
        p=np.vstack(rows)[:,-520:]
        weekly=(p*Y[-520:]).reshape(len(p),104,5).sum(axis=2)
        for j,d in enumerate(LENGTHS):
            gross=weekly[:,-d//5:]
            lots=p[:,-d:]
            t=(lots[:,1:]!=0)&(lots[:,1:]*lots[:,:-1]<=0)
            ok=(t.sum(axis=1)+(lots[:,0]!=0))>=8
            counts[j]+=ok.sum()
            if not ok.any():continue
            g=gross[ok]
            Z=(g/np.maximum(np.linalg.norm(g,axis=1)[:,None],1e-8)).astype(np.float32)
            val=np.abs(Z@signs[-d//5:]).max(axis=0)
            mx[j]=np.maximum(mx[j],val)
    batch=[]
    for _,_,x in candidates():
        batch.append(x)
        if len(batch)==40:
            process(batch)
            batch=[]
    if batch: process(batch)
    results=[]
    pooled=mx.max(axis=0)
    for i,d in enumerate(LENGTHS):
        v=fixed[i]
        results.append(dict(days=d,eligible=counts[i],observed=v[0],search_best=mx[i,0],
                     fixed_p=(1+sum(v[1:]>=v[0]))/(B+1),
                     family_p=(1+sum(mx[i,1:]>=v[0]))/(B+1),
                     all_windows_p=(1+sum(pooled[1:]>=v[0]))/(B+1)))
    report=pd.DataFrame(results)
    print(report.round(5).to_string(index=False),flush=True)
    print('tests',counts.sum(),'95th percentile',np.quantile(pooled[1:],.95))
    report.to_csv(OUT/'selection.csv',index=False)
    pd.DataFrame({'best_placebo':pooled[1:],'fixed_340':fixed[2][1:]}).to_csv(OUT/'placebos.csv',index=False)

if __name__=='__main__':
    evaluate()
