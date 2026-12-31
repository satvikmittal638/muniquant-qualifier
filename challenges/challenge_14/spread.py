"""Is the historical average spread useful in risk sizing? No API access here."""
from audit import *
from variants import Case,run,policy,STARTS,BARS,variances
from plateau import sessions,boot,scores

def spread_estimator(keys):
    # A completed hour's spread is divided by the prior expanding mean in the same group.
    s=H.avg_spread_usd
    expected=s.groupby(keys).transform(lambda g:g.expanding(min_periods=10).mean().shift())
    relative=(s/expected).fillna(1.)
    # Use the previous 12 completed observations, only at the next day's open.
    return relative.rolling(12).mean().shift().fillna(1.).to_numpy()[::12]

def forecast():
    s=H.avg_spread_usd
    print('Historical min, mean, max, count exact 5bp',s.min(),s.mean(),s.max(),np.isclose(s,.0005*C).sum())
    sd=R.reshape(-1,12).std(1)
    rms=np.sqrt((R.reshape(-1,12)**2).mean(1))
    px=1e4*np.log(H.high/H.low).to_numpy()/np.sqrt(4*np.log(2))
    park=np.sqrt((px.reshape(-1,12)**2).mean(1))
    level=VAR[::12]**.5
    split=D.date.dt.year.to_numpy()
    a=(split<2024)&(np.arange(len(D))>=60)
    b=split>=2024
    for label,y in [('daily std',sd),('rms',rms),('Parkinson',park)]:
        for tag,proxy in [('hour',spread_estimator([hour])),('hour news',spread_estimator([hour,ANY]))]:
            estimates=[]
            for cols in [[level],[proxy],[level,proxy]]:
                x=np.column_stack([np.ones(len(D)),*cols])
                pred=x@np.linalg.lstsq(x[a],y[a],rcond=None)[0]
                estimates.append((pred-y)**2)
            err=np.stack(estimates,axis=1)
            print(label,tag,'R2 price, spread and joint; lift 2024,25,26',
                  np.round(1-err[b].mean(0)/y[b].var(),5),
                  np.round([(err[split==j,0]-err[split==j,2]).mean()/y[split==j].var()
                             for j in [2024,2025,2026]],4))
            v=(err[b,0]-err[b,2])
            draws=np.random.default_rng(1414).integers(len(v),size=(5000,int(np.ceil(len(v)/20)),1))
            idx=(draws+np.arange(20)).reshape(len(draws),-1)[:,:len(v)]%len(v)
            print('20d bootstrap lift interval',np.quantile(v[idx].mean(1)/y[b].var(),[.025,.975]))

def simulate_spread():
    base=Case()
    raw=VAR[::12]
    rows=[]
    for tag,keys in [('hour',[hour]),('hour news',[hour,ANY])]:
        ratio=spread_estimator(keys)
        for weight in (0.,.15,.25,.35):
            level=((1-weight)*raw+weight*ratio**2)
            adjust=(.9*level+.1).clip(.45,3)
            pol=policy(base,risk_scale=adjust)
            if weight==0:
                assert np.array_equal(pol,policy(base))
            disjoint,positions=sessions(pol,base)
            sc=scores(disjoint)
            all_scores=[]
            for k in range(STARTS[0],L-BARS+1,60):
                sr=run(pol,base,k,k+BARS)['sr170']
                all_scores.append(sr)
                rows.append(dict(normalization=tag,weight=weight,start=k//12,sr170=sr))
            all_scores=np.array(all_scores)
            if not weight:
                ref=all_scores
                parent=sc
                bt=boot(disjoint)
            print(tag,weight,'mean min W10 wins, rolling mean p10 wins%, 95% change',
                  np.round([sc.mean(),sc.min(),sc[-1],sum(sc>parent),all_scores.mean(),
                       np.quantile(all_scores,.1),100*(all_scores>ref+1e-10).mean(),
                       *np.quantile(boot(disjoint)-bt,[.025,.975])],4))
    pd.DataFrame(rows).to_csv(ROOT/'spread_windows.csv',index=False)

if __name__=='__main__':
    forecast()
    simulate_spread()
