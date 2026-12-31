"""Secondary tests of ambiguous price-action and calendar hypotheses in the follow-up."""
from audit import *
from variants import STARTS,Case,run,policy
from backtest import BARS


def main():
    sums=Y.reshape(-1,12)
    print('Residual opening two vs rest, correlation',np.corrcoef(sums[:,:2].sum(1),sums[:,2:].sum(1))[0,1])
    # Count the first opposing sentiment event per category and day, using intraday events only.
    conflict=np.zeros(L,bool)
    for cat,g in N[N.window=='intraday'].groupby('category'):
        pos=np.isin(I,g.i[g.sentiment=='positive']).reshape(-1,12)
        neg=np.isin(I,g.i[g.sentiment=='negative']).reshape(-1,12)
        both=np.maximum.accumulate(pos,axis=1)&np.maximum.accumulate(neg,axis=1)
        conflict|=(both&(np.cumsum(both,axis=1)==1)).ravel()
    print('First intraday conflict, count and residual',conflict.sum(),edge(Y[conflict]))
    tests=Family()
    tests.add('first intraday conflict',conflict*Y)
    upper=shift(D.high)[day]
    lower=shift(D.low)[day]
    market=np.where(P>upper,1,np.where(P<lower,-1,0))*(day>0)
    first=np.cumsum(abs(market).reshape(-1,12),axis=1).ravel()==1
    for flag in (market,market*first):
        x=-flag*forward(Y,3)
        print('Prior high low fade n, mean, t',sum(flag!=0),edge(x[flag!=0]))
    signals={'prior high low':market,'first break':market*first}
    for step in (100,250,500):
        dist=P-np.round(P/step)*step
        signals[f'cross {step}']=np.sign(dist)*(dist*shift(dist)<0)*(abs(dist-shift(dist))<step/2)
        for limit in [5,10,20]:
            signals[f'level {step} band {limit}']=np.sign(dist)*(abs(dist)<limit)
    rv=pd.Series(R.reshape(-1,12).std(1))
    for k in (1,5,20):
        r=rv.rolling(k).mean().shift()
        ref=r.expanding(60).mean()
        feat=(r/ref-1).fillna(0)
        jump=r.pct_change(k).fillna(0)
        for n,v in [('level',feat),('change',jump)]:
            # Sample forward returns on non-overlapping dates. Use one start per horizon.
            for h in (1,5,20):
                y=forward(sums.sum(1),h)
                pulse=np.zeros(L)
                pulse[::12*h]=(y*v.to_numpy())[::h]
                tests.add(f'vol {n} {k} horizon {h}',pulse)
    for n,s in signals.items():
        for h in (1,3,12):
            tests.add(f'{n} h{h}',s*forward(Y,h))
    tests.test('price_controls')
    case=Case()
    pol=policy(case)
    for name,trade in [('plain',None),('Fri 15',-((weekday==4)&(hour==15)).astype(int)),
                       ('first breakout fade',-market*first)]:
        sc=np.array([run(pol,case,k,k+BARS,extra=trade)['sr170'] for k in STARTS])
        print(name,'mean SR170',sc.mean(),sc.round(2))

if __name__=='__main__':
    main()
