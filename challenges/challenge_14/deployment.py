"""Policy-level deployment checks. Uses the ten fixed sessions and the known day-one state."""
from forecast_models import *
from variants import TONNES,START
from scipy.stats import binom


def candidates():
    t=T*np.where(G,-3.5,13.5)
    m=np.full(L,13.5)
    return {'deployed':schedule(t,m),'skip short open':schedule(t,m,delay=True),
            'risk x1.25':schedule(t,m,risk_multiplier=1.25),
            'risk x0.8':schedule(t,m,risk_multiplier=.8),
            'constant risk':policy(Case(scaling='constant')),
            'flat intraday':policy(Case(flat=True)),
            'half opening short forecast':schedule(t*np.where((hour==8)&G,.5,1.),m),
            'no short':schedule(t*(~G),m),'no long':schedule(t*G,m),
            'no macro':schedule(t,m*0),'half macro':schedule(t,m*.5)}


def condition(results):
    # Draw contiguous runs of 5 weeks. Match day one with a short Tuesday in all draws.
    # Weekly blocks are taken after execution and do not re-run the model on a spliced price path.
    rng=np.random.default_rng(22414)
    n=20000
    long=(T&~G)[STARTS[0]::60].astype(int)
    first=rng.choice(np.flatnonzero(long==0),n)
    origins=np.column_stack([first,rng.integers(len(long),size=(n,6))])
    indices=(origins[:,:,None]+np.arange(5)).reshape(n,-1)[:,:34]%len(long)
    count=long[indices].sum(1)
    print('rare long count, p10 median p90',np.quantile(count,[.1,.5,.9]))
    rows=[]
    for name,(r,q) in results.items():
        w=r.reshape(-1,60)
        m=w.mean(1)[indices].mean(1)
        ms=(w**2).mean(1)[indices].mean(1)
        sr=MULT*m/np.sqrt(ms-m*m)
        if name=='deployed':
            ref=sr.copy()
        rows.append(dict(policy=name,p10=np.quantile(sr,.1),median=np.median(sr),
                         low=np.median(sr[count<=4]),typical=np.median(sr[(count>=5)&(count<=9)]),
                         high=np.median(sr[count>=10]),beats=np.mean(sr>ref+1.e-10)))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'conditioned.csv',index=False)
    print(df.round(3).to_string(index=False))


def stress(results):
    # Freeze every policy's realized exposure and alter each signal's conditional mean.
    # This tests dependence on the model, rather than assuming realized excess moves repeat.
    ix=STARTS[:,None]+np.arange(BARS)
    rows=[]
    forecasts={'equal hours':(13.5,-3.5,-3.5,13.5),'flat short open':(13.5,-3.5,0.,13.5),
               'short strong open':(13.5,-3.5,-7.,13.5),'weak long':(7.,-3.5,-3.5,13.5),
               'weak short':(13.5,-1.75,-1.75,13.5),'weak macro':(13.5,-3.5,-3.5,7.),
               'all weaker':(10.,-2.5,-2.5,10.)}
    mapped={}
    for name,(r,q) in results.items():
        nav=START*np.cumprod(np.column_stack([np.ones(len(r)),1+r[:,:-1]]),axis=1)
        # Reuse the contemporaneous residual variance and correlation within each calendar week.
        # Integrate over symmetric flips after removing event-category means, including clock effects.
        lots=q*TONNES*P[ix]/nav
        turnover=abs(np.diff(q,axis=1,prepend=0))
        cost=2.5*TONNES*P[ix]*turnover/nav
        cost[:,-1]+=2.5*TONNES*C[ix[:,-1]]*abs(q[:,-1])/nav[:,-1]
        resid=Y[ix].copy()
        for flag in [T&~G,T&G,~T&M]:
            for h in range(8,20):
                select=(flag&(hour==h))[ix]
                if select.any():
                    resid[select]-=resid[select].mean()
        row={'policy':name}
        for label,(tl,ts,opening,ma) in forecasts.items():
            mu=(T*np.where(G,np.where(hour==8,opening,ts),tl)+ma*M)[ix]
            expected=lots*mu-cost
            noise=lots*resid
            # Average first and second moments over opposite signs of each week's residuals.
            m=expected.mean()
            variance=(expected**2+noise**2).mean()-m*m
            row[label]=MULT*m/np.sqrt(variance)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'drift_stress.csv',index=False)
    print(df.round(3).to_string(index=False))


def main():
    results={tag:sessions(table,Case()) for tag,table in candidates().items()}
    condition(results)
    stress(results)


if __name__=='__main__':
    main()
