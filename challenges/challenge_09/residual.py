"""Cross-check the second note on daily residuals and the microstructure. Research only."""
from friday import *
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from research import stamp

def old(x,k=1):
    return pd.Series(x).shift(k).to_numpy()

def features():
    # At each 08:00 use previous prices and completed news only.
    x={'weekday':dow,'month':days.dt.month.to_numpy(),'day':days.dt.day.to_numpy()}
    for k in range(1,21):
        x['ret'+str(k)]=old(simple,k)
    for k in [3,5,10,14,20,40,60]:
        price=pd.Series(op[::12])
        y=pd.Series(simple).shift(1)
        x[f'ema{k}']=(price/price.ewm(span=k,adjust=False).mean()-1).to_numpy()
        x[f'sum{k}']=y.rolling(k).sum().to_numpy()
        x[f'vol{k}']=y.rolling(k).std().to_numpy()
        x[f'rsi{k}']=(y.clip(lower=0).rolling(k).sum()/y.abs().rolling(k).sum()).to_numpy()
    for name in ['avg_spread_usd','volume_lots']:
        v=h[name].to_numpy().reshape(-1,12)
        x[name]=old(v.mean(axis=1))
        x[name+'_close']=old(v[:,-1])
    for tags,df in n.groupby(['category','window','sentiment']):
        ids=ix[df.index]
        obs=ids>=0
        for stat,wt in [('count',None),('strength',df.strength.to_numpy()[obs])]:
            a=np.bincount(ids[obs]//12,weights=wt,minlength=N)
            if tags[1]=='intraday':a=old(a)
            x['_'.join(tags)+'_'+stat]=a
    return pd.DataFrame(x)

def nonlinear():
    x=features()
    # Attached training span begins in 2020. Missing warm-up values handled by the tree.
    tr=(years>=2020)&(years<=2023)
    test=years>=2024
    lin=np.column_stack([np.ones(N),fri&absent,fri&~absent,past(simple,3),past(simple,8)])
    ols=np.linalg.lstsq(lin[tr],simple[tr],rcond=None)[0]
    pred=lin@ols
    print('Features',x.shape[1],'OLS OOS corr',round(corr(pred[test],simple[test]),4))
    y=simple-pred
    report=[]
    for label,target in [('daily',simple),('residual',y)]:
        for its in [30,100]:
            model=HistGradientBoostingRegressor(max_depth=2,max_iter=its,early_stopping=False,random_state=9)
            model.fit(x[tr],target[tr])
            f=model.predict(x[test])
            a=x[test].copy()
            a['weekday']=0
            report.append([label,its,corr(f,target[test]),corr(model.predict(a),target[test])])
    print(pd.DataFrame(report,columns=['target','trees','corr','weekday_forced_mon']).round(4).to_string(index=False))
    q=days.dt.to_period('Q')
    biased=simple-pd.Series(simple).groupby(q).transform('mean').to_numpy()
    for tag in ['ema40','rsi14','sum60']:
        v=x[tag].to_numpy()
        ok=np.isfinite(v)
        print(tag,'raw vs within-quarter correlation t proxy',
              [round(corr(v[ok],r[ok])*np.sqrt(ok.sum()),2) for r in [simple,biased]])
    # Does a fixed daily sine account for much of the variation?
    a=np.arange(N)
    best=0
    for period in np.arange(5,15.001,.01):
        freq=2*np.pi*a/period
        X=np.column_stack([np.ones(N),np.sin(freq),np.cos(freq)])
        fit=X@np.linalg.lstsq(X,simple,rcond=None)[0]
        r2=corr(fit,simple)**2
        if r2>best:
            best=r2; period_best=period
    print('Sine scan max R2, period',round(best,5),round(period_best,2))

def other():
    k=(ix>=0)&(n.window=='intraday')
    c=np.bincount(ix[k],minlength=len(T))
    print('Intraday news count effects, means and hour-standardized means')
    for name in ['volume_lots','avg_spread_usd']:
        u=h[name].to_numpy().reshape(-1,12)
        v=((u-u.mean(0))/u.std(0)).ravel()
        print(name,[(j,int(((c==j)&(T%12!=0)).sum()),round(u.ravel()[(c==j)&(T%12!=0)].mean(),3),round(v[(c==j)&(T%12!=0)].mean(),3)) for j in range(4)])
        print(name,'offsets',np.round([v[(np.flatnonzero(c>0)+k).clip(0,len(T)-1)].mean() for k in range(-3,4)],3))
    for cat,w,side,early,duration in [('MACRO','pre_open',0,False,6),('PHYSICAL_DEMAND','intraday',1,True,6),('INVENTORIES','intraday',1,False,1)]:
        a=ix[(n.category==cat)&(n.window==w)&((n.sign==side) if side else True)&((n.timestamp.str.slice(11,13)<'11') if early else True)]
        a=a[(a>=0)&(a+duration<=len(T))]
        changes=1e4*(price[a+duration]/price[a]-1)
        print(cat,len(a),round(changes.mean(),2),round(stats.ttest_1samp(changes,0).statistic,2),'annual means',np.round([changes[years[a//12]==i].mean() for i in range(2020,2027)],1))

if __name__=='__main__':
    with threadpool_limits(1):
        nonlinear()
        other()
