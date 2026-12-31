"""Chronological daily prediction tests with purged labels and a net execution test."""
import os
os.environ['OMP_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
from audit import *
from variants import policy,Case,run,MULT
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def features():
    # Every value except the calendar is shifted to the prior completed day.
    lp=np.log(D.close)
    ret=lp.diff()*1e4
    vol=pd.Series(R.reshape(-1,12).std(1))
    spread=H.avg_spread_usd.groupby(day).mean()
    news=N.groupby(N.i//12)
    frame={}
    for k in (1,5,10,20,60,120,250):
        frame[f'ret{k}']=lp.diff(k)
    for k in (20,60,120,250):
        frame[f'z{k}']=(lp-lp.rolling(k).mean())/lp.rolling(k).std()
    for k in (1,5,20):
        frame[f'vol{k}']=vol.rolling(k).mean()
    frame['volRatio']=vol.rolling(5).mean()/vol.rolling(20).mean()
    frame['lots']=D.volume_lots/D.volume_lots.rolling(20).mean()
    frame['spread']=spread/spread.rolling(20).mean()
    frame['location']=(D.close-D.low)/(D.high-D.low)
    frame['range']=np.log(D.high/D.low)
    frame['count']=news.size().reindex(D.index,fill_value=0)
    frame['balance']=N.sentiment.map({'positive':1,'negative':-1}).groupby(N.i//12).sum().reindex(D.index,fill_value=0)
    frame['strength']=news.strength.mean().reindex(D.index,fill_value=0)
    X=pd.DataFrame(frame).shift()
    X['weekday']=D.date.dt.weekday
    X['month_sin']=np.sin(D.date.dt.month*np.pi/6)
    X['month_cos']=np.cos(D.date.dt.month*np.pi/6)
    assert X.shape[1]==25 and np.isfinite(X.iloc[251:]).all().all()
    return X


def correlation(x,y):
    return np.corrcoef(x,y)[0,1]


def fit():
    X=features()
    dates=np.arange(len(D))
    yr=D.date.dt.year.to_numpy()
    models={'Ridge':make_pipeline(StandardScaler(),Ridge(alpha=100.)),
            'Trees':HistGradientBoostingRegressor(max_iter=50,learning_rate=.05,max_leaf_nodes=5,
                    min_samples_leaf=30,l2_regularization=10.,early_stopping=False,random_state=14)}
    case=Case()
    pol=policy(case)
    summaries=[]
    # Y includes the historical inventory break, so it is descriptive only. The second label
    # has no break date, and the third retains every move. Features never use fitted residuals.
    for label,series in [('diagnostic',Y),('two signals',R-T*np.where(G,-3.5,13.5)-M*13.5),('raw',R)]:
        daily=series.reshape(-1,12).sum(1)
        for k in (1,5,20):
            y=pd.Series(daily).rolling(k).sum().shift(1-k).values
            for name,model in models.items():
                predictions=np.zeros(len(yr))
                top=[]
                corrs=[]
                for test in range(2022,2027):
                    first=np.flatnonzero(yr==test)[0]
                    # Require all k label days to end before the evaluation year.
                    train=(dates>=251)&(dates+k<=first)
                    test_set=yr==test
                    assert dates[train].max()+k<=first
                    model.fit(X.loc[train],y[train])
                    predictions[test_set]=model.predict(X.loc[test_set])
                    eval_set=test_set&(dates+k<=dates[test_set].max()+1)
                    corrs.append(correlation(predictions[eval_set],y[eval_set]))
                    if name=='Ridge':
                        top.append(X.columns[np.argmax(np.abs(model[-1].coef_))])
                valid=(yr>=2022)&np.isfinite(y)
                pred=predictions[valid]
                target=y[valid]
                ic=correlation(pred,target)
                # Evaluate centered forecast covariance with non-overlapping 40-day clusters.
                prod=(pred-pred.mean())*(target-target.mean())
                grouped=np.bincount(np.arange(len(prod))//40,weights=prod)
                t=stat(grouped)
                r2=1-((pred-target)**2).sum()/(target@target)
                # Position is the sign of the trailing mean of overlapping predictions.
                position=np.sign(pd.Series(predictions).rolling(k,min_periods=1).mean().values)
                changes=[]
                for test in range(2022,2027):
                    ix=np.flatnonzero(yr==test)
                    a,b=ix[0]*12,(ix[-1]+1)*12
                    reference=run(pol,case,a,b)['sr170']
                    extra=run(pol,case,a,b,extra=position.repeat(12))['sr170']
                    changes.append(extra-reference)
                summaries.append(dict(target=label,days=k,model=name,correlation=ic,stat40=t,
                                      r2_zero=r2,positive_years=sum(x>0 for x in corrs),
                                      mean_change=np.mean(changes),wins=sum(x>0 for x in changes),
                                      ridge_top=' '.join(top)))
    df=pd.DataFrame(summaries)
    df.to_csv(ROOT/'daily_models.csv',index=False)
    print(df.round(4).to_string(index=False))

if __name__=='__main__':
    fit()
