"""Paired rolling replays for proposed deployment changes. All weekly starts overlap."""
import numpy as np
import pandas as pd
from variants import Case, cases, run, policy, STARTS, BARS, MULT, ou, L, D, T, G, M, ROOT
from scipy.stats import binomtest


def compare():
    summary=[]
    for name in ['actual','skip 08 short','combined 5','13 cap one clip','13 cap two clips','13 cap ideal','13 cap plus OU']:
        case=cases()[name]
        pol=policy(case)
        extra=ou()*2 if name=='13 cap plus OU' else None
        for start in range(STARTS[0],L-BARS+1,60):
            m=run(pol,case,start,start+BARS,extra=extra)
            summary.append(dict(start=D.date[start//12],long_days=sum((T&~G)[start:start+BARS:12]),case=name,**m))
    df=pd.DataFrame(summary)
    frame=df.pivot(index='start',columns='case',values='sr170')
    table=df.groupby('case').agg(mean=('sr170','mean'),med=('sr170','median'),
           p10=('sr170',lambda a:a.quantile(.1)),minimum=('sr170','min'),negative=('sr170',lambda a:sum(a<0)),
           ret=('ret','mean'),maxret=('ret','max'),multi=('multi','mean'))
    table['win_pct']=100*frame.gt(frame.actual,axis=0).mean()
    print(table.round(3).to_string())
    rare=pd.cut(df.long_days,[-1,4,8,35],labels=['0–4','5–8','9+'])
    print(df.groupby(['case',rare],observed=True).sr170.median().unstack().round(3).to_string())
    df.to_csv(ROOT/'paired.csv',index=False,float_format='%.7g')
    print('8/10 two sided sign test',binomtest(8,10).pvalue)
    # Counterfactual cap at identical risk aversion and identical incoming lots.
    pol0=policy(Case())
    widened=policy(Case(cap=13,risk_ratio=13/5))
    count=0
    limit=0
    q=np.zeros(L,dtype=int)
    for s in STARTS:
        q[s:s+BARS]=run(pol0,Case(),s,s+BARS,record=True)[1]
    mask=T&~G&M&(np.arange(L)>=STARTS[0])
    print('Long Tuesday macro collisions',mask.sum(),'binding cap',sum(widened[mask,np.roll(q,1)[mask]+13]>5))


if __name__=='__main__':
    compare()
