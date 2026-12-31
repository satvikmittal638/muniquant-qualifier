"""Recheck the new attachment's extra tests. All market inputs are local to challenge 12."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_1samp
from scipy.signal import periodogram
from robustness import N, d, n, year, lr, realized, risk, tu, we, production, supply, analyst, factor, y
from search import num, tags, strip_known

def test_trend(a,b,mask,z):
    keep=mask&np.isfinite(z)
    z=z[keep]
    z=(z-z.mean())/z.std()
    a=a[keep]
    b=b[keep]
    x=np.column_stack([np.ones(len(a)),a,z,z*a])
    inv=np.linalg.inv(x.T@x)
    beta=inv@x.T@b
    scores=(b-x@beta)*(x@inv[-1])
    se=np.linalg.norm(np.add.reduceat(scores,np.arange(0,len(scores),10)))
    return round(beta[-1]/se,2)

def checks():
    v=lr.sum(axis=1)
    time=np.arange(N)
    for name,a,b in [('production',factor,y),('tue',tu*(supply-.8),v),('wed',we*((analyst<20)-.8),v)]:
        print(name,'interaction with time',test_trend(a,b,year>=2020,time))
    log=pd.Series(np.log(d.open.values))
    rv=pd.Series(realized).shift()
    for name,state in [('log price',log),('mom60',log.diff(60)),('mom200',log.diff(200)),
                       ('rv20',rv.rolling(20).mean()),('rv60',rv.rolling(60).mean()),
                       ('dd',log-log.cummax()),('time',pd.Series(time))]:
        print('2020-24 prod x',name,test_trend(factor,y,(year>=2020)&(year<2025),state.to_numpy()))
    day_counts=n.groupby([n.tradable_from_bar.dt.normalize(),n.category]).size().unstack(fill_value=0).reindex(d.index,fill_value=0)
    for cat in day_counts:
        r=pearsonr(day_counts[cat],realized).statistic
        print(cat,'same-day variance corr, t',round(r,4),round(r*np.sqrt((N-2)/(1-r*r)),3))
    spec=periodogram(v)[1][1:]
    peak=spec.max()/spec.mean()
    print('FFT peak period, ratio, simple exp null exceedance',N/(1+spec.argmax()),peak,1-(1-np.exp(-peak))**len(spec))
    print('published at minute 0',int((n.timestamp.dt.minute==0).sum()),'minute range',n.timestamp.dt.minute.min(),n.timestamp.dt.minute.max())
    r=lr.ravel()
    prev=pd.Series(r).rolling(12).sum().shift().values
    for threshold in (200,250,300,-200,-250,-300):
        indices=np.where((prev*np.sign(threshold)>abs(threshold))&(np.arange(len(r))+12<=len(r)))[0]
        chosen=[]
        for i in indices:
            if not chosen or i-chosen[-1]>=12:
                chosen.append(i)
        response=np.array([r[i:i+12].sum() for i in chosen])
        print('12h extremes',threshold,len(chosen),'mean, t, p',
              np.round([response.mean(),*ttest_1samp(response,0)],4))
    early=(year>=2020)&(year<2025)
    rng=np.random.default_rng(12)
    sigma=lr.std(axis=0)
    for a,b in [(tu&supply,tu&~supply),(early&production,early&~production)]:
        cov=np.cov(lr[a].T)/a.sum()+np.cov(lr[b].T)/b.sum()
        w=np.diag(1/cov.diagonal())
        def draw(mask):
            z=lr[mask]
            return z[rng.integers(len(z),size=(3000,len(z)))].mean(axis=1)
        def errors(z):
            costs=[]
            for power in range(3):
                x=sigma**power
                fit=(z@w@x)/(x@w@x)
                costs.append(((z-fit[:,None]*x)**2@w.diagonal()))
            return np.stack(costs)
        costs=errors(draw(a)-draw(b))
        print('Shape bootstrap win rates and 95% chi-squared difference vs linear sigma',
              np.bincount(costs.argmin(axis=0))/3000,np.quantile(costs[2]-costs[1],[.025,.975]))
    # A raw daily spread need not be an independent shock. Test the closing-hour difference
    # after controlling for factor x year and time remaining, on Wednesdays with early news.
    g=we&(analyst<18)
    diff=lr[g,-1]-(lr[g,:-1]*(np.arange(8,19)>=analyst[g,None])).sum(axis=1)/(19-analyst[g])
    print('Early 19:00 paired t after trimming five worst extra moves',ttest_1samp(np.sort(diff)[5:],0))
    print('Early 19:00 paired year means',[(k,round(diff[year[g]==k].mean(),2)) for k in range(2020,2027)])
    # Test whether the simple EWMA is uniformly improved by removing the scaler.
    from my_bot import Strategy,history
    from backtest import replay
    from critique import exact_pnl
    from robustness import resample,sharpe
    bars=list(history())
    for hl in (60,120):
        for clip in (1,2):
            for mask in [year>0,year>=2024,year>=2025,year==2026]:
                returns=[exact_pnl(np.array(replay(Strategy(half_life=hl,wed_open=True,risk_adjust=flag),
                         bars,clips=clip)).reshape(N,12),mask) for flag in [True,False]]
                x,z=returns
                print('Risk removal, HL, clips, n, diff, 95%',hl,clip,mask.sum(),
                      round(sharpe(z)-sharpe(x),5),np.quantile(resample(z)-resample(x),[.025,.975]).round(5))
if __name__=='__main__':
    checks()
