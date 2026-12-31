"""Time-ordered pre-open features, blocked discovery checks, and forward screens."""
from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from deep_check import (N, BREAK, TEST, R, V, VW, CORE, LOW, P, Y, X, DATES, d, h, news, strengths,
                        forecast, sim, HERE, yr)

# A row predicts that day's open to close. Discard intraday information until tomorrow.
def build():
    z = {}
    def add(name,value):
        z[name] = np.asarray(value,dtype=float)
    for a in range(5):
        add(f'weekday {a}',DATES.dt.dayofweek==a)
    add('month start',DATES.dt.day<=5)
    add('month end',DATES.dt.days_in_month-DATES.dt.day<=4)
    add('long gap',DATES.diff().dt.days>1)
    add('two up',X[:,4])
    a = news[news.window!='intraday'].copy()
    a['time']=(pd.to_datetime(a.timestamp)-a.tradable_from_bar).dt.total_seconds()/3600
    a['signed']=a.side*a.strength
    for key,g in a.groupby('bucket'):
        m=strengths[key]
        add(key+' any',m.gt(0))
        add(key+' high',m.ge(.60))
        add(key+' weak',m.gt(0)&m.lt(.55))
        add(key+' intensity',m)
        add(key+' count',g.groupby('day').size().reindex(range(N),fill_value=0))
        add(key+' early',g.groupby('day').time.min().reindex(range(N),fill_value=1)
            < (-10 if 'after_close' in key else -1.5))
    for col in ['window','category']:
        for key,g in a.groupby(col):
            by=g.groupby('day')
            for tag,arr in [('net strength',by.signed.sum()),('dispersion',by.signed.std()),
                            ('first',by.side.first()),('last',by.side.last()),('count',by.size()),
                            ('conflict',by.side.nunique().eq(2)),('mean sign',by.side.mean())]:
                add(f'{key} {tag}',arr.reindex(range(N),fill_value=0).fillna(0))
    for key,m in strengths.items():
        prev=m.gt(0).shift(1,fill_value=False)
        add('lag '+key,prev)
        if 'intraday' not in key:
            add('repeat '+key,prev&m.gt(0))
    add('prod lag', np.r_[0,CORE[:-1]])
    add('days since prod',pd.Series(np.where(CORE,np.arange(N),np.nan)).ffill().shift().rsub(pd.Series(np.arange(N))).clip(0,20))
    width=d.high-d.low
    bar_end=(d.close-d.open)/width
    volume=h.volume_lots.to_numpy().reshape(-1,12)
    spread=h.avg_spread_usd.to_numpy().reshape(-1,12)
    vol=pd.Series(V)
    single={'return':pd.Series(Y),'range':width/d.open,'body':bar_end,'abs body':bar_end.abs(),
            'upper wick':(d.high-np.maximum(d.close,d.open))/width,
            'lower wick':(np.minimum(d.close,d.open)-d.low)/width,
            'close location':(d.close-d.low)/width,'volume':d.volume_lots,'variance':vol,
            'up share':pd.Series((R>0).mean(1)),'spread':pd.Series(spread.mean(1)),
            'worst hour':pd.Series(R.min(1)),'best hour':pd.Series(R.max(1)),
            'hour trend':pd.Series((R[:,1:]*R[:,:-1]).mean(axis=1)/V),
            'efficiency':pd.Series(Y/np.abs(R).sum(1)),
            'signed volume':pd.Series(np.sum(volume*np.sign(R),axis=1)/volume.sum(1)),
            'illiquidity':pd.Series(np.mean(np.abs(R)/np.maximum(volume,1),axis=1))}
    for k in [1,3,6]:
        for tag,section in [('open',slice(0,k)),('close',slice(-k,None))]:
            single[f'{tag} {k} return']=pd.Series(R[:,section].sum(1))
            single[f'{tag} {k} volume']=pd.Series(volume[:,section].mean(1)/volume.mean(1))
            single[f'{tag} {k} variance']=pd.Series((R[:,section]**2).mean(1)/V)
    for key,v in single.items():
        add('lag '+key,v.shift())
        if key in ['variance','spread','range','volume','return','signed volume','up share','efficiency','body','illiquidity']:
            for k in [3,10,30]:
                u=v.rolling(k)
                add(f'{key} mean {k}',u.mean().shift())
                add(f'{key} surprise {k}',((v-u.mean())/(1e-8+u.std())).shift())
    for k in [2,3,5,10,20,60]:
        c=d.close
        delta=c.diff()
        add(f'RSI {k}',(delta.clip(lower=0).ewm(alpha=1/k).mean()/(delta.abs().ewm(alpha=1/k).mean()+1e-9)).shift())
        add(f'BB {k}',((c-c.rolling(k).mean())/(c.rolling(k).std()+1e-9)).shift())
        add(f'drawdown {k}',(c/c.rolling(k).max()-1).shift())
        add(f'new high {k}',c.eq(c.rolling(k).max()).shift())
        add(f'scaled trend {k}',(pd.Series(Y).rolling(k).sum()/vol.rolling(k).sum().pow(.5)).shift())
        add(f'down {k}',pd.Series(Y).lt(0).rolling(k).sum().eq(k).shift())
    features=pd.DataFrame(z).replace([np.inf,-np.inf],np.nan).fillna(0.)
    # Mechanistic combinations of the 12 high-frequency headline groups.
    base=['MACRO negative pre_open','MACRO positive pre_open','MACRO negative after_close',
          'PRODUCTION positive pre_open','PRODUCTION negative pre_open','PRODUCTION positive after_close',
          'TRADE_POLICY negative after_close','TRADE_POLICY positive after_close','TRADE_POLICY positive pre_open']
    keys=[k+' any' for k in base]+['lag MACRO negative intraday','lag PRODUCTION positive intraday',
             'lag TRADE_POLICY positive intraday','two up','prod lag','lag return','lag volume','lag variance']
    pairs={f'{u} x {v}':features[u]*features[v] for u,v in combinations(keys,2)}
    group={f'prod x {key}':CORE*features[key] for key in features if not key.startswith('lag ') or ' ' not in key[4:]}
    return pd.concat([features,pd.DataFrame(pairs),pd.DataFrame(group)],axis=1).astype(float)


def residualize(k, A):
    return A-k@np.linalg.lstsq(k,A,rcond=None)[0]


def screen(features,lo,hi,early=False,boot=3999):
    # Partial out the four historical effects before the break and the deployed trigger after.
    rows=slice(lo,hi)
    controls=X[rows] if early else X[rows][:,[0,5]]
    F=features.to_numpy()[rows]
    e=residualize(controls,Y[rows])
    W=residualize(controls,F)
    corr=np.sqrt((W**2).sum(0))
    usable=(corr>1e-7)&(((W**2).sum(0)**2/np.maximum((W**4).sum(0),1e-12))>=15)
    W=W[:,usable]
    # Self-normalized scores. A single wild sign per contiguous five-trading-day block.
    scores=W*e[:,None]
    block=np.add.reduceat(scores,np.arange(0,hi-lo,5),axis=0)
    block/=np.maximum(np.linalg.norm(block,axis=0),1e-12)
    z=block.sum(0)
    out=pd.DataFrame(dict(feature=features.columns[usable],score=z))
    out['p_max']=np.nan
    if boot:
        rng=np.random.default_rng(1011+lo)
        maxima=np.max(np.abs(rng.choice([-1.,1.],size=(boot,len(block)))@block),axis=1)
        out['p_max']=(1+(maxima[:,None]>=abs(z)[None,:]).sum(0))/(1+boot)
    return out.set_index('feature').sort_values('score',key=abs,ascending=False)


def split_check(f):
    table=[]
    for label,lo,hi in [('early',0,BREAK),('recent',BREAK,N),('2025',1048,1309),('2026',1309,N)]:
        result=screen(f,lo,hi,lo==0)
        table.append(result.add_prefix(label+' '))
        print(label,len(result),'tests',int((result.p_max<.05).sum()),'adjusted hits')
        print(result.head(6).round(4).to_string())
    table=pd.concat(table,axis=1)
    print('weak / repeat')
    print(table.reindex(['PRODUCTION positive pre_open weak','prod x prod lag','prod lag']).round(3).to_string())
    print('top recent, other years')
    print(table.sort_values('recent score',key=abs,ascending=False).head(10).round(3).to_string())
    print('2025 leaders in 2026')
    print(table.sort_values('2025 score',key=abs,ascending=False).head(10).round(3).to_string())
    table.to_csv(HERE/'feature_scores.csv')


def forward(f):
    # Expanding training data since the break. Refit every 65 trading days.
    # Compare forecasts of the residual, after subtracting a training-only core mean.
    # Split until 2026 begins. No outcome or hyperparameter selection in the test fold.
    A=f.to_numpy()
    model_names=['best feature','ridge','trees']
    predictions=np.zeros((N,3))
    residual=np.zeros(N)
    for split in range(1309,N,65):
        end=min(split+65,N)
        tr=slice(BREAK,split)
        te=slice(split,end)
        x=A[tr]
        y=Y[tr]
        k=X[:,[0,5]]
        beta=np.linalg.lstsq(k[tr],y,rcond=None)[0]
        e=y-k[tr]@beta
        residual[te]=Y[te]-k[te]@beta
        coeff=np.linalg.lstsq(k[tr],x,rcond=None)[0]
        raw=x-k[tr]@coeff
        nz=(raw.std(0)>1e-6)&(((raw**2).sum(0)**2/np.maximum((raw**4).sum(0),1e-12))>=15)
        z=((A[BREAK:end]-k[BREAK:end]@coeff)[:,nz]/raw[:,nz].std(0)).clip(-4,4)
        a,b=z[:len(y)],z[len(y):]
        scores=(a.T@e)/np.maximum((a**2).sum(0),1.e-8)
        top=np.argmax(abs(a.T@e)/np.maximum(1.e-8,np.linalg.norm(a,axis=0)))
        predictions[te,0]=b[:,top]*scores[top]
        predictions[te,1]=Ridge(alpha=4*a.shape[1]).fit(a,e).predict(b)
        forest=ExtraTreesRegressor(n_estimators=200,max_depth=4,min_samples_leaf=18,
                                  max_features=.25,random_state=11,n_jobs=1)
        predictions[te,2]=forest.fit(a,e).predict(b)
        print('Fold',DATES.iloc[split].date(),'training winner',f.columns[nz][top])
    for model,hat in zip(model_names,predictions.T):
        valid=np.arange(N)>=1309
        err=residual[valid]
        gain=1-((err-hat[valid])**2).sum()/(err**2).sum()
        cor=np.corrcoef(hat[valid],err)[0,1]
        # Only add on flat days with a prediction beyond twice the 5 bp round trip.
        on=np.where(CORE,-1,np.where(abs(hat)>10,np.sign(hat),0))
        print(model,'incremental R2 %.4f, IC %.4f, extra days %d'%(gain,cor,((on!=0)&~CORE&valid).sum()),
              'return, Sharpe, trades',np.round(sim(1309,N,direction=on,clips=True),5))
    print('base',sim(1309,N))


if __name__=='__main__':
    f=build()
    print('features',f.shape)
    split_check(f)
    forward(f)
