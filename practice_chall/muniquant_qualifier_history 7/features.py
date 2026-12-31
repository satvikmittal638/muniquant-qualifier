"""Price, liquidity and event features computed strictly as of each bar open."""
from audit import *
from scipy.stats import ttest_ind
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

def liquidity():
    has_news=np.bincount(news.bar,minlength=len(h))>0
    f=h[['volume_lots','avg_spread_usd']].reset_index(drop=True)
    groups=[hour,has_news]
    # Estimate separate hour/news baselines strictly from earlier days.
    moving=f.groupby(groups).transform(lambda a:a.shift().rolling(90,min_periods=15).mean())
    ratio=f/moving
    return has_news, ratio

def features():
    flags,liq=liquidity()
    r=pd.Series(shift(lr.ravel()))
    scale=r.rolling(120,min_periods=24).std().clip(lower=10).fillna(40)
    x={'hour':hour,'weekday':h.index.weekday,'prevVol':liq.volume_lots.shift(),
       'prevSpread':liq.avg_spread_usd.shift(),'newsNow':flags*1.,
       'volatility':scale,'lag132':r.shift(131)/scale,
       'lag132extreme':r.shift(131).where(r.shift(131).abs()>65,0)/scale}
    for k in (1,3,6,12,24,48,96,192):
        x['r'+str(k)]=r.rolling(k).sum()/scale/np.sqrt(k)
    for k in (6,12,24,48,96):
        x['skip'+str(k)]=r.shift(k).rolling(k).sum()/scale/np.sqrt(k)
    for k in (8,14,21,28):
        x['rsi'+str(k)]=(rsi(k)-50)/20
    for k in (12,20,48,96):
        z=(C-C.rolling(k).mean())/C.rolling(k).std()
        x['bb'+str(k)]=z
        x['break'+str(k)]=(C>C.shift(1).rolling(k).max()).astype(float)-(C<C.shift(1).rolling(k).min()).astype(float)
    for f,s in [(8,24),(12,26),(16,48),(24,96)]:
        x['ema'+str(f)]=ema(f,s)
    for lag in [1,2,3,11]:
        x[f'day{lag}']=np.repeat(shift(D,lag),12)/scale/np.sqrt(12)
    x['today']=np.r_[np.zeros((N,1)).T,lr.cumsum(1)[:,:11].T].T.ravel()/scale
    x['volTrend']=x['prevVol']*ema(12,26)
    x['momentum']=momentum()
    for cat in sorted(news.category.unique()):
        a=news.loc[news.category.eq(cat)]
        for s in (False,True):
            subset=a[a.positive==s]
            hits=np.bincount(subset.bar,minlength=len(h))
            name=cat[:3]+('+' if s else '-')
            x[name]=hits
            x[name+'12']=pd.Series(hits).rolling(12).sum()
    x['AR']=slot(ar,14,16)
    x['lateAR']=slot(late,14,17)
    x['demandAR']=slot(demand&ar,14,16)
    x['macro']=slot(macro)
    return pd.DataFrame(x).replace([np.inf,-np.inf],0).fillna(0)

def assess_liquidity():
    flags,liq=liquidity()
    print('Volume and spread at 15',h[hour==15].groupby(flags[hour==15])[['volume_lots','avg_spread_usd']].mean())
    trend=ema(12,26)
    ret=trend*R.ravel()
    v=liq.volume_lots.shift().to_numpy()
    for m in [pre,rec,post]:
        ix=np.repeat(m,12)&np.isfinite(v)
        q=pd.qcut(v[ix],4,labels=False)
        vals=ret[ix]
        print(m.sum(), 'volume quartiles, prior bar only',np.round([vals[q==k].mean() for k in range(4)],2),
              'Welch high-low',round(ttest_ind(vals[q==3],vals[q==0],equal_var=False).statistic,2))
    # The more actionable test includes turnover when a bar moves between buckets.
    for t in [.8,1,1.2]:
        print('volume filter',t,sharpes(trend*(v>t))[:5].round(2))

def forecast(X,k,kind,updating):
    target=pd.Series(lr.ravel()).rolling(k).sum().shift(1-k).to_numpy()
    pred=np.zeros(len(op))
    start=12*sum(~rec)
    stride=85*12 if updating else len(op)
    for j in range(start,len(op),stride):
        model=(make_pipeline(StandardScaler(), Ridge(alpha=1000)) if kind=='ridge' else
               HistGradientBoostingRegressor(max_iter=70,max_depth=3,learning_rate=.05,
                     min_samples_leaf=100,l2_regularization=50,early_stopping=False,random_state=7))
        # Purge targets that touch the evaluation block.
        tr=slice(max(120,j-12*420) if updating else 120,j-k+1)
        te=slice(j,min(len(op),j+stride))
        model.fit(X.iloc[tr],target[tr])
        pred[te]=model.predict(X.iloc[te])
    valid=np.isfinite(target)
    corr=[np.corrcoef(pred[idx],target[idx])[0,1] for m in (rec,post,last)
          for idx in [np.repeat(m,12)&valid]]
    # Non-overlapping holdings for the forecast horizon. 2x estimated cost buffer.
    pos=np.repeat((np.sign(pred)*(abs(pred)>10))[::k],k)[:len(op)]
    return np.round(corr,3),np.round(sharpes(pos)[2:5],2)

if __name__=='__main__':
    assess_liquidity()
    x=features()
    with threadpool_limits(limits=1):
        for name,X in [('technical',x.iloc[:,:list(x).index('ANA-')]),('all',x)]:
            for k in [1,4,12]:
                for model in ['ridge','tree']:
                    for updating in [False,True]:
                        print(name,k,model,updating,*forecast(X,k,model,updating))
