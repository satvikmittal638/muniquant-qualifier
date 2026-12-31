"""Expanding-time challengers fitted exclusively on already closed days."""
from inference import tilt
from followup import *
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import ExtraTreesRegressor

def design():
    # Every row refers to the next open. All OHLCV features are lagged.
    z=n[(first<len(h))].copy()
    z['bar']=first[z.index]
    values=z.pivot_table(index='bar',columns='code',values='strength',aggfunc='max',fill_value=0).reindex(H,fill_value=0)
    data={'Daily':core,'policy':Q[day],'Thu':prev[day]*(wd==3),'rv':v5[day],
          'lag volume':lag(h.volume_lots.values),'lag spread':lag(h.avg_spread_usd.values),
          'lag range':lag((h.high-h.low).values/ap),'price':np.log(ap/2600)}
    for i in range(5):
        data['wd'+str(i)]=wd==i
    for i in range(12):
        data['bar'+str(i)]=step==i
    for k in [1,3,6,12,24,60,120,240]:
        x=past(k)/(np.sqrt(k)*v5[day])
        data['z'+str(k)]=x
        data['sma'+str(k)]=(ap/avg(ap,k)-1)/v5[day]*1e4/np.sqrt(k)
    for code in values:
        if '_in_' in code:
            y=values[code].values
            data['strength'+code]=y
            data['presence'+code]=(y>0)
            data['int'+code]=(y>0)*data['z6']
        elif (values[code]>0).sum()>350:
            data['daily'+code]=strength[code].values[day]
    X=pd.DataFrame(data).fillna(0).values.astype(float)
    assert np.isfinite(X).all()
    return X

def run():
    x=design()
    stop=np.minimum(H+6,12*(day+1))
    y=(prices[stop]/ap-1)*1e4
    v=tilt(mtrade(same_day=True))
    rows=[]
    for regime,origin in [('expanding',20),('late only',split)]:
        start=split if origin==20 else split+85
        pred={k:np.zeros(len(H)) for k in ['Ridge','Trees']}
        for t in range(start,N,85):
            train=(day>=origin)&(day<t)&(step>0)
            test=(day>=t)&(day<t+85)&(step>0)
            assert stop[train].max()<=H[test].min()
            scl=StandardScaler().fit(x[train])
            xs=scl.transform(x[train])
            xt=scl.transform(x[test])
            for k,model in [('Ridge',Ridge(alpha=.3*len(xs))),
                            ('Trees',ExtraTreesRegressor(n_estimators=80,max_depth=6,
                              min_samples_leaf=45,random_state=7021,n_jobs=1))]:
                model.fit(xs,y[train])
                pred[k][test]=model.predict(xt)
        # 15bp prediction hurdle vs 5bp round trip. Allow six bars or close.
        for k,fore in pred.items():
            p=pulse(abs(fore)>15,np.sign(fore),6,True)
            for version,pos in [('V1',core),('V2',v),('Standalone',p),
                    ('V2 idle',np.where(v==0,p,v)),('V2 aligned',np.where(v*p<0,v,blend(p,v)))]:
                for l,u in [(start,N),(N-170,N),(start,N-170)]:
                    rows.append(dict(regime=regime,model=k,version=version,l=l,u=u,**analyse(pos,l,u)))
    df=pd.DataFrame(rows)
    df.to_csv(OUT/'hourly_ml.csv',index=False)
    print(df.pivot(index=['regime','model','version'],columns=['l','u'],values='sr').round(3).to_string())
if __name__=='__main__':
    run()
