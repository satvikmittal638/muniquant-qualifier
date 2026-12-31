"""Ask whether the prior event adds evidence beyond the effect of the current event."""
from audit import *
from variants import Case,policy,run,BARS,STARTS


def compare():
    cats={cat:np.isin(I,N.i[N.category==cat]) for cat in N.category.unique()}
    family=Family()
    for left,events in cats.items():
        prev=shift(pd.Series(events).rolling(6,min_periods=1).max())>0
        for right,now in cats.items():
            # Center the prior flag within each hour conditional on the current event.
            # This is a contrast test, not a trading signal.
            contrast=np.zeros(L)
            for h in range(8,20):
                mask=now&(hour==h)
                if mask.any():
                    contrast[mask]=prev[mask]-prev[mask].mean()
            for k in (1,3,12):
                family.add(f'{left} to {right} h{k}',contrast*forward(Y,k))
    result=family.test('conditional_pairs')
    print(result[result.test=='GEOPOLITICS to PHYSICAL_DEMAND h3'])
    prev=shift(pd.Series(cats['GEOPOLITICS']).rolling(6,min_periods=1).max())>0
    now=cats['PHYSICAL_DEMAND']
    pair=prev&now
    x=forward(Y,3)
    for mask in [I>=0,year<2024,year>=2024,year==2026]:
        a=x[pair&mask]
        b=x[now&~prev&mask]
        print('Pair count, avg, difference, t',len(a),np.round([a.mean(),a.mean()-b.mean(),
              (a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b))],2))
    s=Case()
    p=policy(s)
    for label,events in [('base',np.zeros(L)),('pair',pair),('demand',now),('opening pair',pair&(hour==8))]:
        q=np.maximum.reduce([shift(events.astype(int),j) for j in range(3)])
        scores=np.array([run(p,s,k,k+BARS,extra=q)['sr170'] for k in STARTS])
        print(label,scores.round(2),round(scores.mean(),4))


if __name__=='__main__':
    compare()
