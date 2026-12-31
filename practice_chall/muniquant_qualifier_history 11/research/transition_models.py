"""Independent model check. Fixed model settings. All forecasts use past labels only."""
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge,Lasso
from sklearn.ensemble import RandomForestRegressor,HistGradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler
from deep_check import strengths, news, h, N, R, Y, CORE, DATES, VW, BREAK, TEST, HERE
from transitions import prev,lag

def daily():
    known=strengths.loc[:,~strengths.columns.str.endswith('intraday')]
    x=np.column_stack([strengths.shift().fillna(0),known,lag,np.eye(5)[DATES.dt.dayofweek],
                       prev,lag.sum(1),np.sqrt(VW)])
    assert x.shape==(N,110)
    return x

def hourly():
    # Construct every start-of-bar row, then restrict to six-hour targets within a day.
    i=np.arange(N*12)
    past=np.column_stack([np.r_[np.zeros(k),R.ravel()[:-k]] for k in range(1,13)])
    intraday=news[news.window=='intraday'].copy()
    intraday['signed']=intraday.strength*intraday.side
    at=intraday.pivot_table(index='tradable_from_bar',columns='category',values='signed',aggfunc='sum')
    flows=at.reindex(h.timestamp,fill_value=0.).fillna(0.).groupby(i//12).cumsum()
    x=np.column_stack([past,np.eye(12)[i%12],flows,CORE.repeat(12),prev.repeat(12),
                       np.sqrt(VW).repeat(12),lag.sum(1).repeat(12)])
    assert x.shape==(12*N,37)
    return x.reshape(N,12,-1)[:,:7]

def forecasts(x,y,ids,folds):
    # Base forecast is the train-only average outcome conditional on the core signal.
    out=[]
    for start,cut,end in folds:
        tr=(ids>=start)&(ids<cut)
        te=(ids>=cut)&(ids<end)
        q=CORE[ids].astype(int)
        mu=np.array([y[tr&(q==k)].mean() for k in range(2)])
        resid=y-mu[q]
        scale=StandardScaler().fit(x[tr])
        a,b=scale.transform(x[tr]),scale.transform(x[te])
        models={'ridge':Ridge(alpha=len(a)), 'lasso':Lasso(alpha=10.),
                'tree2':DecisionTreeRegressor(max_depth=2,min_samples_leaf=20,random_state=11),
                'tree3':DecisionTreeRegressor(max_depth=3,min_samples_leaf=20,random_state=11),
                'rf':RandomForestRegressor(n_estimators=160,max_depth=3,min_samples_leaf=15,
                                          max_features=.5,n_jobs=1,random_state=11),
                'hist':HistGradientBoostingRegressor(max_iter=60,max_depth=2,min_samples_leaf=20,
                                                     learning_rate=.05,early_stopping=False,random_state=11)}
        p={key:m.fit(a,resid[tr]).predict(b) for key,m in models.items()}
        out.append(pd.DataFrame(dict(day=ids[te],actual=y[te],resid=resid[te],**p)))
    return pd.concat(out,ignore_index=True)

def summarize(label,f):
    result=[]
    for key in f.columns[3:]:
        e=f.resid.to_numpy()
        pred=f[key].to_numpy()
        g=~CORE[f.day.to_numpy()]
        # Diagnostic sign strategy only on eligible days. Use real returns, not residuals.
        sign=np.sign(pred[g])
        realized=sign*f.actual.to_numpy()[g]-5*abs(sign)
        profit=pd.Series(realized).groupby(f.day.to_numpy()[g]).sum()
        sd=pred.std()
        result.append(dict(sample=label,model=key,n=len(f),ic=np.corrcoef(pred,e)[0,1] if sd>1e-9 else np.nan,
                           inc_r2=1-np.sum((e-pred)**2)/(e@e),
                           net_bp=realized.mean(),day_t=profit.mean()*np.sqrt(len(profit))/profit.std()))
    return result

if __name__=='__main__':
    days=np.arange(N)
    rows=[]
    for label,folds in [('daily last170',[(BREAK,TEST,N)]),
                        ('daily 2026 refit',[(BREAK,k,min(k+65,N)) for k in range(1309,N,65)])]:
        rows.extend(summarize(label,forecasts(daily(),Y,days,folds)))
    xs=hourly()
    ys=np.lib.stride_tricks.sliding_window_view(R,6,axis=1).sum(axis=2)
    for label,hours in [('overlapping',list(range(7))),('nonoverlap',[0,6])]:
        x=xs[:,hours].reshape(-1,37)
        y=ys[:,hours].ravel()
        rows.extend(summarize(label,forecasts(x,y,days.repeat(len(hours)),[(1048,1309,N)])))
    report=pd.DataFrame(rows)
    print(report.round(5).to_string(index=False))
    report.to_csv(HERE/'transition_models.csv',index=False)
