"""Price indicators, split-day changes and trailing evidence, all lagged at order time."""
from audit import *
from variants import Case,run,policy,STARTS,BARS
from plateau import sessions,scores,boot


def streams():
    price=pd.Series(P)
    lr=pd.Series(shift(R))
    for name,group in [('day',day),('week',WK),('month',H.timestamp.dt.to_period('M'))]:
        yield name,price/price.groupby(group).transform('first')-1
    for k in (12,36,60,120,240,600,3000):
        high=price.rolling(k).max()
        low=price.rolling(k).min()
        yield f'donchian{k}',(price-low)/(high-low)
        yield f'drawdown{k}',price/high-1
        yield f'runup{k}',price/low-1
        yield f'signs{k}',np.sign(lr).rolling(k).mean()
    for k in (2,3,5,14,28):
        a=lr.clip(lower=0).ewm(alpha=1/k,adjust=False).mean()
        b=(-lr).clip(lower=0).ewm(alpha=1/k,adjust=False).mean()
        yield f'RSI{k}',a/(a+b)
    line=price.ewm(span=12,adjust=False).mean()-price.ewm(span=26,adjust=False).mean()
    yield 'oscillator',line-line.ewm(span=9,adjust=False).mean()
    for k in (1,3,12,60):
        yield f'accel{k}',np.log(price).diff(k).diff(k)
    for k in (12,60,120,240):
        yield f'skew{k}',lr.rolling(k).skew()
        yield f'asymmetry{k}',(lr*abs(lr)).rolling(k).sum()/(lr**2).rolling(k).sum()
    spread=H.avg_spread_usd.shift()
    for k in (12,60,240):
        base=spread.rolling(k)
        yield f'spread z{k}',(spread-base.mean())/base.std()
        yield f'spread jump{k}',spread.diff(k)


def scan():
    rows=[]
    fam=Family()
    for name,x in streams():
        valid=x.notna().values
        # Centering and rescaling are for association tests. Only completed prices enter the feature.
        z=((x-x.mean())/x.std()).fillna(0).values
        for k in (1,6,12,60):
            y=forward(Y,k)
            sample=valid&(I+k<=L)
            value=z*(y-y[sample].mean())*sample
            label=f'{name} h{k}'
            fam.add(label,value)
            week=by_week(value)
            rows.append([label,stat(week),stat(by_week(value*(year<2024))),
                        stat(by_week(value*(year>=2024)))])
    table=pd.DataFrame(rows,columns=['test','score','early','late'])
    print('number over 2.3 abs',sum(abs(table.score)>2.3))
    out=fam.test('stream_tests')
    tab=out.merge(table,on='test')
    tab.to_csv(ROOT/'stream_tests.csv',index=False)
    print(tab[tab.test.str.contains('3000')].round(3).to_string(index=False))


def gate(idx,profit,horizon,n,cutoff):
    # At i only include events whose last bar has already closed.
    ix=np.flatnonzero(idx)
    values=profit[ix]
    indices=np.searchsorted(ix+horizon,ix,side='right')
    on=np.zeros(len(ix),bool)
    for j,end in enumerate(indices):
        prev=values[max(0,end-n):end]
        if len(prev)==n:
            on[j]=edge(prev)[1]>cutoff
    fraction=[]
    for a in STARTS:
        test=(ix>=a)&(ix<a+BARS)
        fraction.append(np.mean(on[test]))
    print('history, min t, fraction active given warmup, per session',n,cutoff,
          on[indices>=n].mean(),np.round(fraction,3))
    good=np.zeros(L,bool)
    good[ix]=on
    return good


def risk():
    inventory_ok=gate(V,-forward(R,3),3,40,2)
    tue=T&G&(hour==8)
    tue_ok=gate(tue,-1e4*(np.roll(C,-11)/P-1),12,20,0)
    ix=np.flatnonzero(tue)
    r9=1.e4*(C[ix+11]/P[ix+1]-1)
    off=pd.Series(r9).rolling(20).mean().shift().values>=0
    print('09 short disabled full and W9, W10 mean',off.mean(),off[(ix>=STARTS[-2])&(ix<STARTS[-1])].mean(),
          r9[ix>=STARTS[-1]].mean())
    macro_ok=gate(M,R,1,40,0)
    b=Case()
    pol=policy(b)
    base,_=sessions(pol,b)
    # Test an explicit live adjustment. After three full bars on long Tuesdays add the
    # morning direction. After seven full bars on shorts fade the morning direction.
    add=np.zeros(L)
    for sel,k,sign in [(T&~G,3,1),(T&G,7,-1)]:
        pulse=sign*np.sign(P[k::12]-P[::12])*sel[::12]
        add.reshape(-1,12)[:,k:]=pulse[:,None]
    approaches={'intraday':add,'macro off':None,'short off':None}
    for label,x in approaches.items():
        table=pol.copy()
        if label=='macro off':
            # Only replace the current macro action, keeping all other positions unchanged.
            # Future plans already assume no later macro arrival.
            import variants
            saved=variants.M
            try:
                variants.M=M&macro_ok
                table=policy(b)
            finally:
                variants.M=saved
        if label=='short off':
            import variants
            saved=variants.T
            try:
                variants.T=T&(~G|daily(tue_ok))
                table=policy(b)
            finally:
                variants.T=saved
        sim,_=sessions(table,b,x)
        print(label,'mean, wins, paired interval',scores(sim).mean(),sum(scores(sim)>scores(base)+1e-10),
              np.quantile(boot(sim)-boot(base),[.025,.975]))


if __name__=='__main__':
    scan()
    risk()
