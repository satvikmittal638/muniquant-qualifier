"""Supplemental tests for the second note. Offline only."""
from deep_checks15 import (np,pd,rsi,adaptive,ec,pd6,eod,current,rolling,score,r,c,o,h,n,d,days,
                          old,new,year,years,wd,hr,ix,fee,H,D,N,calendar,trigger,mon,fri)
from scipy.stats import ttest_ind
from threadpoolctl import threadpool_limits
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


def audit_lots(w, cost=fee):
    pos=0
    held=np.zeros(N)
    for i in range(1,N):
        pos += max(-5,min(5,w[i]-pos))
        held[i]=pos
    value=25*((c-o)*held-cost*o*np.abs(np.diff(held,prepend=0)))
    value[-1]-=cost*25*c[-1]*abs(held[-1])
    equity=np.r_[1e6,1e6+value.cumsum()]
    assert (abs(held)*25*o*(1+cost)<=equity[:-1]).all()
    drawdown=1-equity/np.maximum.accumulate(equity)
    return value/equity[:-1],drawdown.max(),np.count_nonzero(np.diff(held))


def stress():
    base=rolling(current)[0]
    rng=np.random.default_rng(15)
    ids=rng.integers(0,N//60,(5000,34))
    def boot(v):
        x=v[12:].reshape(-1,60)
        s=x.sum(1)[ids].sum(1)
        ss=(x*x).sum(1)[ids].sum(1)
        return s/np.sqrt(ss-s**2/H)
    base_boot=boot(audit_lots(current)[0])
    print("Lookback, median paired SR change, fraction better, 10th percentile, disjoint better")
    for k in (40,60,80,90,100,110,120,130,140,150,180,210,240):
        sr=rolling((current+adaptive(k)).clip(-5,5))[0]
        print(k,np.round([np.median(sr-base),np.mean(sr>base),np.percentile(sr,10),sum(sr[::-170]>base[::-170])],3))
    print("Strategy, full/late SR, doubled cost full/late, 1h delay full/late, max DD %, adjustments, bootstrap SR change 5/50/95, chance of improvement")
    for label,extra in [("base",0),("RSI",adaptive()),("energy",ec),("PD",pd6),("all",adaptive()+ec+pd6)]:
        w=(current+extra).clip(-5,5)
        v,dd,count=audit_lots(w)
        delta=boot(v)-base_boot
        sc=[score(vv[mask]) for vv in [v,audit_lots(w,fee*2)[0],audit_lots(np.r_[0,w[:-1]])[0]]
            for mask in [years>0,years>=2025]]
        print(label,np.round(sc+[dd*100,count]+list(np.percentile(delta,[5,50,95]))+[np.mean(delta>0)],3))
    print("RSI flip contributions, by year and calendar day")
    extra=adaptive()
    pnl=extra*r-fee*abs(np.diff(extra,prepend=0))
    for mask in [years==j for j in range(2021,2027)]:
        print(years[mask][0],np.round([score(pnl[mask])]+[pnl[mask&(wd.repeat(12)==k)].sum()*100 for k in range(5)],2))


def clusters():
    print("Extra burst checks, tradable dates, 12h simple returns, absolute moves and average spread differences")
    sd=n[n.category.eq('SUPPLY_DISRUPTION')]
    prod=n[n.category.eq('PRODUCTION')&n.sentiment.eq('positive')]
    def present(x):
        return np.isin(days,x.day)
    no=~present(prod)
    none_pm=~present(prod[prod.window.eq("after_close")])
    for label,mask,lag in [('no production twice',no&np.r_[False,no[:-1]],1),
                           ('no production after close twice',none_pm&np.r_[False,none_pm[:-1]],0),
                           ('supply pre and after',present(sd[sd.window.eq("pre_open")])&present(sd[sd.window.eq("after_close")]),0),
                           ('supply 3 windows',np.logical_and.reduce([present(sd[sd.window.eq(w)]) for w in ('pre_open','after_close','intraday')]),1)]:
        for era in [old,new]:
            when=days[era&(days<D-lag)]
            active=mask[when]
            j=when+lag
            x=(c[12*j+11]/o[12*j]-1)*10000
            spread=h.avg_spread_usd.to_numpy().reshape(-1,12).mean(1)[j]
            xvol=np.sqrt(np.mean(r.reshape(-1,12)[j]**2,axis=1))*10000
            print(label,year[when][0],sum(active),end=" ")
            if sum(active)>=5:
                for y in [x,abs(x),spread,xvol]:
                    print(np.round([y[active].mean()-y[~active].mean(),ttest_ind(y[active],y[~active],equal_var=False).statistic],2),end=" ")
            print()


def nw_t(y,x,lags=24):
    good=np.isfinite(y)&np.isfinite(x).all(axis=1)
    a=x[good]
    a=(a-a.mean(0))/a.std(0)
    a=np.column_stack([np.ones(len(a)),a])
    inverse=np.linalg.pinv(a.T@a)
    beta=inverse@a.T@y[good]
    v=(y[good]-a@beta)[:,None]*a
    s=v.T@v
    for k in range(1,lags+1):
        m=v[k:].T@v[:-k]
        s+=(1-k/(lags+1))*(m+m.T)
    return beta[1]/np.sqrt((inverse@s@inverse)[1,1])


def predictive():
    # 100 transparent pre-bar features. No reference training code was provided.
    from sklearn.inspection import permutation_importance
    past=pd.Series(r).shift()
    x={}
    for k in [1,2,3,4,6,8,12,18,24,36,48,60,120,240,720]:
        x[f"move{k}"]=past.rolling(k).sum()
        x[f"rms{k}"]=np.sqrt((past**2).rolling(k).mean())
    for k in [6,12,24,48,120,240,720,1800]:
        prices=pd.Series(o)
        x[f"z{k}"]=(prices-prices.rolling(k).mean())/prices.rolling(k).std(ddof=0)
    x["spread_rel"]=h.avg_spread_usd.shift()/o
    x["vol_rel"]=h.volume_lots.shift()/h.volume_lots.shift().rolling(60).mean()
    x["price_inv"]=1/o
    x["intra"]=o/o[::12].repeat(12)-1
    x["day_lag"]=(pd.Series(d.close).pct_change().shift().fillna(0)).to_numpy().repeat(12)
    for w in range(5):
        x[f"day{w}"]=(wd.repeat(12)==w).astype(float)
    for k in range(12):
        x[f"hour{k}"]=(hr==k).astype(float)
    for cat in sorted(n.category.unique()):
        g=n[n.category.eq(cat)]
        signed=np.bincount(g.bar,weights=np.where(g.sentiment=='positive',1.,-1.),minlength=N)[:N]
        for k in [1,3,6,12]:
            x[cat+str(k)]=pd.Series(signed).rolling(k,min_periods=1).sum()
    x['pair']=eod
    x['RSI']=rsi
    x['FriMon']=calendar
    x['prior_vol']=pd.Series(r*r).rolling(60).mean().shift()
    raw=pd.DataFrame(x).replace([np.inf,-np.inf],np.nan)
    assert raw.shape[1]==100
    y12=np.r_[c[11:]/o[:-11]-1,np.full(11,np.nan)]
    spread=raw[['spread_rel','price_inv','rms24']].to_numpy()
    print("Lagged spread simple correlation and 24-lag HAC t controlling for inverse price and realized volatility")
    for era in [np.ones(N,bool),old.repeat(12),new.repeat(12)]:
        print(np.round([pd.Series(y12[era]).corr(pd.Series(spread[era,0])),nw_t(y12[era],spread[era])],4))
    print("Purged yearly walk-forward, one-hour target. Correlations and net sign-only SR170")
    importance=[]
    x=raw.fillna(0)
    with threadpool_limits(limits=1):
        for y in range(2022,2027):
            start=ix[years==y][0]
            train=ix<start-12
            test=years==y
            sc=StandardScaler().fit(x[train])
            u=sc.transform(x[train])
            v=sc.transform(x[test])
            print(y,end=" ")
            for alg in [Ridge(alpha=500),HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=8,min_samples_leaf=60,
                        l2_regularization=5,learning_rate=.06,early_stopping=False,random_state=15)]:
                alg.fit(u,1e4*r[train])
                pred=alg.predict(v)
                w=np.sign(pred)
                pnl=w*r[test]-fee*abs(np.diff(w,prepend=0))
                print(np.round([np.corrcoef(pred,r[test])[0,1],score(pnl)],3),end=" ")
                if isinstance(alg,HistGradientBoostingRegressor):
                    imp=permutation_importance(alg,v,1e4*r[test],n_repeats=3,random_state=15)
                    importance.append(imp.importances_mean)
            print()
    vals=pd.Series(np.mean(importance,axis=0),index=x.columns).sort_values(ascending=False)
    print("Top mean held-out permutation importance",vals.head(8).round(5).to_dict())
    print("Intraday return rank",vals.index.get_loc("intra")+1)





def stress_loss():
    """Sensitivity only. Freeze historical signals and remove a fixed hourly drift from realized PnL."""
    w=(current+adaptive()).clip(-5,5)
    indicators=[np.sign(calendar)*(1-eod),eod]
    # Compare first 20+ day losses to their realized root sum of squares.
    # Monitor uses only CLOSED bars, assessed at each trading day boundary.
    def replay(start,shock,monitor):
        stop=start+H
        equity=1e6
        pos=0
        ret=[]
        seen=np.zeros(2)
        ss=np.zeros(2)
        trim=np.zeros(2,bool)
        for i in range(start,stop):
            if i%12==0 and i>=start+240 and monitor:
                trim |= (seen < -2.5*np.sqrt(ss))
            target=0 if i==start else w[i]
            group=np.array([a[i] for a in indicators])
            if (trim & (group!=0)).any():
                target=np.sign(target)*np.ceil(abs(target)/2)
            qty=np.clip(target-pos,-5,5)
            pos+=qty
            move=r[i]-shock[i]
            delta=25*o[i]*(pos*move-abs(qty)*fee)
            if i==stop-1:
                delta-=25*c[i]*abs(pos)*fee
            ret.append(delta/equity)
            equity+=delta
            seen+=group*move
            ss+=(group*move)**2
        return score(ret),trim.any()
    print("Fixed path stress. Median and worst SR170 and count of windows with trims out of nine")
    for label,g in [('normal',0.*r),('weekday',.00025*calendar),('news',.0007*eod),('both',.00025*calendar+.0007*eod)]:
        for monitor in [False,True]:
            res=np.array([replay(N-j*H,g,monitor) for j in range(9,0,-1)])
            print(label,monitor,np.round([np.median(res[:,0]),res[:,0].min(),res[:,1].sum()],3))


if __name__=="__main__":
    stress()
    clusters()
    predictive()
    stress_loss()
