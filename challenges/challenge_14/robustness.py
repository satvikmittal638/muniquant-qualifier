"""Out-of-period likelihoods, expanding forecasts, and clustered uncertainty."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from audit import (N, M, V, G, A, B, J, J_SO_FAR, BASE, Y, R, H, D, I, WK, VAR, SD,
                   T, ANY, year, hour, weekday, shift, edge, daily, by_week, stat, ROOT)
from validation import live_series, common, fixed_series, path


def macro():
    # Fit historical price innovations without the macro adjustment, conditional on known signals.
    x = Y + 13.5*M
    tr = M & (year < 2024)
    test = M & (year >= 2024)
    controls = (~M)&(hour>8)&ANY&(year<2024)
    sd = SD*np.std(Y[controls]/SD[controls])
    # At most one event per day, which is incompatible with simple independent superposition.
    print('max events per day M,I',M.reshape(-1,12).sum(1).max(),V.reshape(-1,12).sum(1).max())
    print('residual SD / control SD',np.std(Y[M]/sd[M]))
    def ll(pi, effect):
        if pi==1:
            return norm.logpdf(x,effect,sd)
        return np.logaddexp(np.log1p(-pi)+norm.logpdf(x,0,sd), np.log(pi)+norm.logpdf(x,effect,sd))
    def fit(pi):
        b=minimize_scalar(lambda m:-ll(pi,m)[tr].sum(),bounds=(0,80),method='bounded')
        return b.x, ll(pi,b.x)
    uni,baseline=fit(1)
    rows=[]
    for pi in np.arange(1,11)/10:
        mu, logp=fit(pi)
        gain=logp-baseline
        rows.append(dict(fraction=pi,shift=mu,training=gain[tr].sum(),test=gain[test].sum(),
                         test_se=np.linalg.norm(by_week(gain*test))))
    print('Mixtures vs common shift, train through 2023')
    print(pd.DataFrame(rows).round(2).to_string(index=False))
    print('33 bp injection fixed, 40%:',(ll(.4,33)-baseline)[test].sum())

    info=N.loc[(N.window=='intraday')&(N.category=='MACRO')&(N.sentiment=='positive')].sort_values('i')
    assert np.array_equal(info.i,np.flatnonzero(M))
    buckets=H.volume_lots.groupby([hour,ANY]).transform(lambda a:a.expanding(5).mean())
    vol=shift(H.volume_lots/buckets)
    counts=np.bincount(N.i,minlength=len(H))
    Z=pd.DataFrame(dict(strength=info.strength.to_numpy(),minute=info.timestamp.dt.minute.to_numpy(),
                        hour=hour[M],weekday=weekday[M],peers=counts[M]-1,prior=shift(R)[M],
                        absprior=abs(shift(R)[M]),recent=shift(pd.Series(R).rolling(12).sum())[M],
                        variance=VAR[M],gap=shift(H.avg_spread_usd)[M],relvol=vol[M],
                        geo=G[M],pre=B[M],neg=A[M],intraday=J_SO_FAR[M])).astype(float)
    Z=Z.fillna(0)
    # For this feature test remove only the Tuesday forecast, not the retrospectively dated inventory break.
    resp=(R-T*np.where(G,-3.5,13.5))[M]
    yr=year[M]
    for key, model in [('ridge',make_pipeline(StandardScaler(),Ridge(alpha=400))),
                       ('trees',ExtraTreesRegressor(n_estimators=150,min_samples_leaf=30,
                                                    random_state=2026,max_features=.6,n_jobs=1))]:
        pred=np.zeros(len(yr))
        base=np.zeros(len(yr))
        for k in range(2022,2027):
            train=yr<k
            model.fit(Z[train],resp[train])
            pred[yr==k]=model.predict(Z[yr==k])
            base[yr==k]=resp[train].mean()
        valid=yr>=2022
        err=resp[valid]-base[valid]
        improv=1-((resp[valid]-pred[valid])**2).sum()/(err**2).sum()
        print(key, 'forward R2 over constant',round(improv,4),
              'corr',round(np.corrcoef(pred[valid]-base[valid],err)[0,1],4))
    return pd.DataFrame(rows)


def price_fold():
    """Test a small generic nonlinear forecast. Each test year sees only the past."""
    # Exclude high, low, volume and spread from this model as live feed availability varies.
    Z={}
    p=H.open
    for k in (1,2,3,6,12,24,48,120):
        Z[f'lag{k}']=shift(R,k)
        Z[f'mom{k}']=p.pct_change(k)*1e4
        if k>=3:
            Z[f'bb{k}']=(p-p.rolling(k).mean())/p.rolling(k).std(ddof=0)
            Z[f'vol{k}']=shift(pd.Series(R).rolling(k).std())
    Z.update(hour=hour,wd=weekday,news=ANY,priorNews=shift(ANY.astype(int)),
             pre=B,neg=A,intra=J_SO_FAR,geo=G,overnight=shift(R)*(hour==9))
    z=pd.DataFrame(Z).fillna(0)
    x=R-T*np.where(G,-3.5,13.5)-M*13.5
    preds=np.zeros(len(R))
    for k in range(2022,2027):
        fit=(year<k)&(year>=k-2)&~M&~V
        test=year==k
        model=ExtraTreesRegressor(n_estimators=100,max_depth=6,min_samples_leaf=80,
                                  random_state=337,max_features=.6,n_jobs=1)
        model.fit(z[fit],x[fit])
        preds[test]=model.predict(z[test])
        pos=np.sign(preds)*(abs(preds)>5)
        pnl=pos*R-2.5*abs(pos-shift(pos))
        print('Price model',k,'corr',round(np.corrcoef(preds[test],x[test])[0,1],4),
              'trade bars',np.count_nonzero(pos[test]),'net bp',round(pnl[test].sum(),1))


def uncertainty():
    # Calendar week as unit. Compare same sampled weeks in all strategies.
    # Ten-week circular moving blocks preserve local persistence in volatility.
    fixed=common()
    start,end=24,len(R)
    idx=np.arange(start,end)
    q=live_series()(start,end)
    q2=fixed_series(fixed['Pasted equal'])(start,end)
    q3=fixed_series(fixed['Tuesday + macro fixed'])(start,end)
    q4=live_series(inventory_bp=-12)(start,end)
    # Money P&L per bar, scaled by initial capital for comparability across resamples.
    def money(q):
        a=H.open.to_numpy()[idx]*25
        pnl=(H.close.to_numpy()[idx]*25-a)*q-abs(np.diff(q,prepend=0))*a*.00025
        pnl[-1]-=abs(q[-1])*25*H.close.iloc[-1]*.00025
        return pnl.reshape(-1,60)
    weekly=np.stack([money(x) for x in (q,q2,q3,q4)])
    rng=np.random.default_rng(73)
    for first in (0, np.searchsorted(year[start::60],2024), np.searchsorted(idx[::60],1253*12)):
        w=weekly[:,first:]
        n=w.shape[1]
        sample=(rng.integers(n,size=(5000,(n+9)//10,1))+np.arange(10)).reshape(5000,-1)[:,:n]%n
        srs=[]
        for series in w:
            avg=series.mean(1)[sample].mean(1)
            ms=(series**2).mean(1)[sample].mean(1)
            srs.append(avg/np.sqrt(ms-avg**2))
        print('start',D.date.iloc[2+first*5].date(),n,'weeks')
        for name,vec in [('live',srs[0]),('live minus pasted',srs[0]-srs[1]),
                         ('live minus fixed',srs[0]-srs[2]),('inventory increment',srs[3]-srs[0])]:
            print(name,np.quantile(vec,[.025,.5,.975]).round(4))

    # Circular weekday-preserving placebo, retaining original event clusters.
    daily09=(D.close.to_numpy()/H.open.to_numpy()[1::12]-1)*1e4
    group=G[::12][2:]
    for name,mask in [('Tuesday',T[::12][2:]),('others',~T[::12][2:])]:
        ret=daily09[2:]
        diffs=[]
        for offset in range(0,len(ret),5):
            mark=np.roll(group,offset)
            diffs.append(ret[mask&~mark].mean()-ret[mask&mark].mean())
        p=(abs(np.array(diffs))>=abs(diffs[0])).mean()
        print(name,'spread',round(diffs[0],2),'circular placebo p',round(p,4))
    # Test the 49-day condition mentioned in the note, including the future flag only as a diagnostic.
    case=G & ~A & ~B & daily(J)
    for name,v in [('full',R),('resid',Y),('known only',Y*J_SO_FAR)]:
        pnl=(v*case).reshape(-1,12).sum(1)[case[::12]]
        print('49 days',name,np.round(edge(pnl),2))


if __name__=='__main__':
    macro()
    uncertainty()
    price_fold()
