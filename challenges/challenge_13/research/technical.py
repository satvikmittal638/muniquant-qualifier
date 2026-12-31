"""Public close-only technicals from the guide and price-overextension tests.
A stateful rule starts each replay flat. Entries use only previous closes.
"""
from intraday import *

def smooth(x,n,alpha):
    valid=x.dropna()
    seed=valid.index[n-1]
    a=valid.loc[seed:].copy()
    a.loc[seed]=valid.iloc[:n].mean()
    return a.ewm(alpha=alpha,adjust=False).mean().reindex(x.index)

def hysteresis(x,cut,mode=1):
    # 1 lot on an extreme until it crosses zero. MACD uses direct direction.
    orders=np.zeros(len(x),int)
    for start in FOLDS:
        pos=0
        for i in range(start*12+1,(start+170)*12):
            v=x[i-1]
            if v>cut:pos=-1
            elif v<-cut:pos=1
            elif pos*v>=0:pos=0
            orders[i]=mode*pos
    return orders.reshape(-1,12)

def technicals():
    x=H.close
    fast=smooth(x,12,2/13)
    slow=smooth(x,26,2/27)
    hist=(fast-slow)-smooth(fast-slow,9,.2)
    d=x.diff()
    u=smooth(d.clip(lower=0),14,1/14)
    v=smooth(-d.clip(upper=0),14,1/14)
    rsi=100*u/(u+v)
    yield 'RSI 14',hysteresis((rsi.fillna(50)-50).values,20)
    yield 'MACD 12 26 9 trend',hysteresis(hist.to_numpy(),0,-1)
    yield 'MACD 12 26 9 fade',hysteresis(hist.to_numpy(),0)
    for k in [20,60]:
        z=(x-x.rolling(k).mean())/x.rolling(k).std(ddof=0)
        for cut in [1.,1.5,2.]:
            yield f'Bollinger {k} {cut}',hysteresis(z.values,cut)
    top=x.rolling(60).max()
    bottom=x.rolling(60).min()
    donch=(x-bottom)/(top-bottom)-.5
    for cut in [.3,.4,.49]:
        yield f'Donchian {cut}',hysteresis(donch.values,cut)
    ratio=x.rolling(12).mean()/x.rolling(48).mean()-1
    std=pd.Series(r).rolling(60).std(ddof=0)/1e4
    for cut in [0.,.005,.01,.015,.02]:
        yield f'xover {cut}',hysteresis(ratio.values,cut)
    for cut in [1.,2.,3.,4.,5.]:
        yield f'xover vol {cut}',hysteresis((ratio/std).values,cut)

def permutation():
    # Conditional null for intraday mean reversion. Flip whole days, preserving
    # same-day continuation and volatility. Regenerate all price filters on each
    # path. Score one-lot hourly exposure gross of costs, clustered by week.
    rng=np.random.default_rng(883)
    scores=[]
    for i in range(40):
        path=r[None,:]*np.repeat(rng.choice([-1.,1.],(50,len(Y))),12,axis=1)
        if i==0:path[0]=r
        x=np.exp(np.cumsum(path/1e4,axis=1))
        def roll(x,n):
            a=np.pad(x.cumsum(1),((0,0),(1,0)))
            return np.pad((a[:,n:]-a[:,:-n])/n,((0,0),(n-1,0)))
        vol=np.sqrt(np.maximum(roll(path**2,60)-roll(path,60)**2,1e-7))/1e4
        vals={}
        for m,n in [(6,24),(12,48),(12,60),(24,72),(24,96)]:
            denom=roll(x,n)
            delta=roll(x,m)/np.maximum(denom,1e-8)-1
            for cut in [0,1,2,3,4,5]:
                p=np.roll(-np.sign(delta)*(abs(delta)>cut*vol),1,axis=1)
                g=(p*path)[:,36*12:].reshape(len(p),-1,60).sum(2)
                for w in [306,104,68]:
                    a=g[:,-w:]
                    vals[f'{m} {n} {cut} {w}']=a.sum(1)/np.maximum(np.linalg.norm(a,axis=1),1e-8)
        scores.append(pd.DataFrame(vals))
    z=pd.concat(scores,ignore_index=True)
    mx=z.abs().max(axis=1)
    df=pd.DataFrame(dict(t=z.iloc[0],fixed_p=(z.abs()>=z.iloc[0].abs()).mean(),
                         joint_p=[(mx>=v).mean() for v in z.iloc[0].abs()]))
    df=df.sort_values('joint_p')
    print(df.head(5))
    print(df.loc[['12 48 0 306','12 48 0 104','12 48 0 68']])
    df.to_csv(OUT/'technical_null.csv')
if __name__=='__main__':
    table=evaluate(technicals(),'tech')
    print(table.pivot(index='name',columns='start',values='net_pct').round(2).to_string())
    permutation()
