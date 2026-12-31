"""Common-random-number stress on one-order execution with a missed tick or a slow fill."""
from forecast_models import *
from variants import FEE_BP,TONNES,START


def replay(table,events,late=False,extra_fee=0.):
    # events is draws x bars x sessions. State and fees evolve on the price of actual execution.
    blocked=np.zeros_like(events[:,0],bool)
    cash=np.full(blocked.shape,float(START))
    q=np.zeros_like(blocked,dtype=int)
    pending=q.copy()
    mean=np.zeros_like(cash)
    square=np.zeros_like(cash)
    for k in range(BARS):
        i=STARTS+k
        want=table[i,q+5]
        issue=(events[:,k]&(want!=q)&~blocked) if k else np.ones_like(blocked)
        actual=np.where(blocked,pending,np.where(issue,q,want))
        # Pending order arrived too late, misses its first bar. Busy at the next decision.
        pending=want
        blocked=issue if late and k else np.zeros_like(blocked)
        change=abs(actual-q)
        assert (change<=5).all() and (abs(actual)<=5).all()
        pnl=TONNES*((C[i]-P[i])*actual-(FEE_BP+extra_fee)*1e-4*P[i]*change)
        if k==BARS-1:
            pnl-=(FEE_BP+extra_fee)*1.e-4*TONNES*C[i]*abs(actual)
        ret=pnl/cash
        cash+=pnl
        q=actual
        mean+=ret
        square+=ret**2
    return MULT*mean/np.sqrt(BARS*square-mean**2)


def main():
    base=T*np.where(G,-3.5,13.5)
    fixed=np.full(L,13.5)
    tables={'actual':schedule(base,fixed),'delay short':schedule(base,fixed,delay=True),
            'tue only':schedule(base,fixed*0),'macro half':schedule(base,fixed*.5),
            'higher risk penalty':schedule(base,fixed,risk_multiplier=1.25)}
    rng=np.random.default_rng(31414)
    rolls=rng.random((100,BARS,len(STARTS)))
    rows=[]
    for name,pol in tables.items():
        no_delay=replay(pol,rolls[:1]<0)
        assert np.allclose(no_delay,scores(sessions(pol,Case())[0]))
        for late in (False,True):
            for prob in [0,.05,.15,.30]:
                simulations=replay(pol,rolls<prob,late)
                rows.append(dict(name=name,late=late,prob=prob,mean=simulations.mean(),
                    p10=np.quantile(simulations,.1),w9=simulations[:,8].mean(),
                    w10=simulations[:,9].mean(),negative=(simulations<0).mean()))
    df=pd.DataFrame(rows)
    df.to_csv(ROOT/'execution.csv',index=False)
    print(df.pivot(index='name',columns=['late','prob'],values='mean').round(3).to_string())
    print(df[df.name=='actual'].round(3).to_string(index=False))

if __name__=='__main__':
    main()
