"""Adverse execution and alternative triggers under the same six-hour gate."""
from inference import tilt
from followup import *
def alternatives():
    triggers={'Any hour':step>0,'Price at midday':step==6,'Any news':np.isin(H,first),
              'Supply negative':mask('SUP_in_n'),'Analyst positive':mask('ANA_in_p'),
              'Non-Macro':~macro&(step>0),'Trade policy negative':mask('TRA_in_n'),'V2':macro}
    qs={'Live':core}
    for c,g in triggers.items():
        qs[c]=tilt(mtrade(slots=g&(step>0),same_day=True))
    rank(qs).to_csv(OUT/'v2_triggers.csv')
    return qs['V2']

def miss(q,choice,delay):
    a=q.copy()
    # Model a busy interval after each change. The in-flight order executes
    # at the shifted close. Suppress stale targets until it confirms.
    last=0
    for i in np.flatnonzero(np.diff(q,prepend=0)):
        if i<last: continue
        if not choice[i]: continue
        end=min(len(q),i+delay[i])
        a[i:end]=a[i-1] if i else 0
        if end<len(q):a[end]=q[i]
        last=end+1
        # If a later target was skipped, restore the current target at next
        # decision. Use one more delay only for an actual new signal.
    return a

def stress(q):
    rng=np.random.default_rng(9227)
    rows=[]
    for l,u in [(0,N),(split,N),(N-170,N)]:
        for name,pos in [('Live',core),('V2',q)]:
            for lag_ in [0,1,2,3]:
                for cost in [2.5,5]:
                    x=analyse(pos,l,u,cost=cost,delay=lag_)
                    rows.append([l,name,lag_,cost,x['net'],x['sr'],x['dd']])
    df=pd.DataFrame(rows,columns=['day','name','delay','cost','net','sr','dd'])
    df.to_csv(OUT/'v2_delays.csv',index=False)
    print(df.pivot(index=['day','delay'],columns=['name','cost'],values='sr').round(3))
    rows=[]
    for i in range(1000):
        delayed=rng.random(len(q))<.30
        ticks=rng.choice([1,2,4],len(q),p=[.75,.2,.05])
        for c,a in [('Live',core),('V2',q)]:
            y=miss(a,delayed,ticks)
            r=paths(y)[0]
            rows.append([i,c,sr(r),sr(paths(y,split)[0]),sr(paths(y,N-170)[0])])
    df=pd.DataFrame(rows,columns=['test','name','all','post','recent'])
    df.to_csv(OUT/'v2_jitter.csv',index=False)
    print(df.groupby('name')[['all','post','recent']].quantile([.05,.50,.95]).round(3))
if __name__=='__main__':
    stress(alternatives())
