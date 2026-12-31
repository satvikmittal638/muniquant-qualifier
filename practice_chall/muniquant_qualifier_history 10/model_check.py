"""Independent ML and technical checks, using a specified feature set and no external data."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from backtest import H,N,T,R,C,O,lag,roll,events,HOUR,YEAR,INV,simulate
from forensic import SIMPLE, SIG, SIGNS, SAME, FUTURE, SCALE

def features():
    feats={f'lag{i}':lag(SIMPLE,i) for i in range(1,7)}
    feats.update(streak=np.sign(SIGNS)*SAME,
                 inventory_intra=INV,volume=lag(H.volume_lots.to_numpy()),
                 spread=lag(H.avg_spread_usd.to_numpy()),volatility=SIG,
                 prior_range=lag(((H.high-H.low)/H.open).to_numpy()))
    for i in range(8,20):
        feats[f'hour{i}']=HOUR==i
    for cat in N.category.unique():
        for sent in ('positive','negative'):
            feats[f'{cat}_{sent}']=events(cat,sent)
    for k in [6,12,24,60]:
        feats[f'trail{k}']=lag(roll(R,k))
    return pd.DataFrame(feats).fillna(0).astype(float)

def run():
    x=features()
    for start,end in [(2021,2023),(2024,2025)]:
        for h,y in [(1,SIMPLE),(3,FUTURE)]:
            ids=np.flatnonzero((YEAR>=start)&(YEAR<=end))
            ids=ids[:len(ids)-h+1]
            for model in [make_pipeline(StandardScaler(),Ridge(alpha=1000)),
                    HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=7,min_samples_leaf=60,
                    l2_regularization=25,learning_rate=.05,random_state=10,early_stopping=False)]:
                model.fit(x.iloc[ids],y[ids])
                name=model.__class__.__name__
                if name=='Pipeline':
                    coef=model[-1].coef_
                    print('Top absolute standardised Ridge coefficients',
                          [(x.columns[i],round(coef[i],2)) for i in np.argsort(abs(coef))[-3:][::-1]])
                print(start,end,h,name,'later correlations by year')
                for year in range(end+1,2027):
                    z=np.flatnonzero(YEAR==year)
                    z=z[:len(z)-h+1]
                    pr=model.predict(x.iloc[z])
                    print(year,round(np.corrcoef(pr,y[z])[0,1],4),end='  ')
                print()
    for a,b in [(12,26),(50,200)]:
        d=pd.Series(O).ewm(span=a,adjust=False).mean()-pd.Series(O).ewm(span=b,adjust=False).mean()
        print('EMA',a,b,simulate(np.sign(d).to_numpy(),72).sharpe*SCALE)
        if a==12:
            diff=d-d.ewm(span=9,adjust=False).mean()
            print('MACD',simulate(np.sign(diff).to_numpy(),72).sharpe*SCALE)
    for k in [20,60]:
        hi=pd.Series(O).shift().rolling(k).max()
        lo=pd.Series(O).shift().rolling(k).min()
        p=pd.Series(np.where(O>hi,1,np.where(O<lo,-1,np.nan))).ffill().fillna(0).to_numpy()
        print('Donchian close',k,simulate(p,72).sharpe*SCALE)
    for flag in [events('ANALYST_RESEARCH','positive'),events('ANALYST_RESEARCH','negative')]:
        g=flag&(SIG>np.nanquantile(SIG,.75))
        print('Analyst high vol',g.sum(),SIMPLE[g].mean())
    for i in [2024,2025,2026]:
        g=INV&(T.dayofweek==3)&(YEAR==i)
        print('Inventory Thursday',i,g.sum(),FUTURE[g].mean())

if __name__=='__main__':
    run()
