"""Trading-day clustered tests on signals known only after the previous tick."""
import pandas as pd
import numpy as np
from deep_check import R,VW,Y,N,BREAK,CORE,LOW,news,h,HERE,X
from scipy.stats import ttest_1samp

def signals():
    # A row predicts a bar from its open. Current-bar values never enter as features.
    u=np.arange(N*12)
    t=u%12
    raw=R.ravel()
    features={}
    def add(key,v):
        features[key]=np.asarray(v,dtype=float)
    def prior(a):
        return np.r_[0.,np.asarray(a).ravel()[:-1]]
    sigma=VW.repeat(12)**.5
    r=prior(raw)/sigma
    close=h.open
    add('last',r)
    vol=h.volume_lots
    spread=h.avg_spread_usd
    # Compare with the last 20 observations in the same hour, excluding this one.
    for name, a in [('volume',vol),('spread',spread),('range',(h.high-h.low)/h.open)]:
        ratio=prior(a/a.groupby(t).transform(lambda z:z.shift().rolling(20).mean()).fillna(1))
        add(name,ratio)
        add('return times '+name,r*ratio)
        add('sign on high '+name,np.sign(r)*(ratio>1.5))
        add('sign on low '+name,np.sign(r)*(ratio<.7))
    width=(h.high-h.low).replace(0,1)
    location=prior((2*h.close-h.high-h.low)/width)
    add('close location',location)
    add('wick imbalance',location-prior((h.close-h.open)/width))
    add('close extreme',np.sign(location)*(abs(location)>.8))
    session_sum=np.cumsum(R,axis=1)-R
    trend=session_sum.ravel()/sigma/np.sqrt(np.maximum(1,t))
    rms=np.sqrt((np.cumsum(R**2,axis=1)-R**2).clip(0).ravel()/np.maximum(1,t))/sigma
    add('session trend',trend)
    add('session trend squared',np.sign(trend)*trend**2)
    add('session scaled vol',rms)
    add('trend fast day',trend*(rms>1.25))
    add('trend slow day',trend*(rms<.75))
    add('last vs trend',r*np.sign(trend))
    add('first-bar move',R[:,0].repeat(12)/sigma*(t>0))
    for cut in (0.75,1.5,2.25):
        add(f'trend high {cut}',trend>cut)
        add(f'trend low {cut}',trend< -cut)
        add(f'shock up {cut}',r>cut)
        add(f'shock down {cut}',r< -cut)
    for k in (2,3,4,6,12,24,48):
        roll=close.rolling(k)
        z=(close-roll.mean())/(roll.std(ddof=0)+1e-7)
        add(f'band score {k}',z)
        add(f'break high {k}',close==roll.max())
        add(f'break low {k}',close==roll.min())
        add(f'trend {k}',pd.Series(r).rolling(k).sum().fillna(0))
        add(f'up run {k}',pd.Series(r>0).rolling(k).sum()==k)
        add(f'down run {k}',pd.Series(r<0).rolling(k).sum()==k)
    for k in [2,4,6,8,10]:
        add(f'at {k} sign',np.sign(trend)*(t==k))
        add(f'at {k} trend',trend*(t==k))
        add(f'at {k} big',np.sign(trend)*(abs(trend)>1)*(t==k))
    # Exact first tradable index. Multiple same-category arrivals in a bar combine.
    g=news[news.window=='intraday'].copy()
    g['i']=g.day*12+g.tradable_from_bar.dt.hour-8
    g['signed']=g.strength*g.side
    for k,b in g.groupby('bucket'):
        m=b.groupby('i').strength.max().reindex(u,fill_value=0).to_numpy()
        add(k+' any',m>0)
        add(k+' high',m>=.6)
        add(k+' weak',(m>0)&(m<.55))
        add(k+' intensity',m)
        add(k+' x trend',m*trend)
        add(k+' first',(m>0)&(np.cumsum((m>0).reshape(N,12),axis=1).ravel()==1))
    for name,arr in [('flow',g.groupby('i').signed.sum()),('intensity',g.groupby('i').strength.sum()),
                     ('count',g.groupby('i').size())]:
        a=arr.reindex(u,fill_value=0).to_numpy()
        add(name,a)
        add(name+' x trend',a*trend)
        add(name+' cumulative',a.reshape(N,12).cumsum(1).ravel())
    for key in list(features):
        if 'intraday' not in key:
            add('production x '+key,features[key]*CORE.repeat(12))
    return pd.DataFrame(features).fillna(0.)

def screen(F,lo,hi,seed):
    # Within each decision hour regress out the existing day effects.
    # All candidate horizons end by the same day's 20:00 close.
    rng=np.random.default_rng(seed)
    K=X[lo:hi] if lo==0 else X[lo:hi][:,[0,5]]
    Q=np.linalg.qr(K)[0]
    matrix=F.to_numpy().reshape(N,12,-1)[lo:hi]
    matrix=matrix-matrix.mean(0)
    step=len(F.columns)
    scores=np.zeros((hi-lo,4*step))
    den=np.zeros_like(scores)
    for hour in range(1,12):
        a=matrix[:,hour,:]
        a=a-Q@(Q.T@a)
        for k,hold in enumerate([1,3,6,12]):
            if hold<12 and hour+hold>12:
                continue
            y=R[lo:hi,hour:hour+hold].sum(1)
            res=y-Q@(Q.T@y)
            scores[:,step*k:step*(k+1)]+=a*res[:,None]
            den[:,step*k:step*(k+1)]+=a**2
    ok=(den.sum(0)**2/np.maximum((den**2).sum(0),1e-10)>=15)
    labels=[f'{col} / {tag}' for tag in ['1h','3h','6h','to close'] for col in F]
    blocks=np.add.reduceat(scores[:,ok],np.arange(0,len(scores),5),axis=0)
    blocks/=np.maximum(np.linalg.norm(blocks,axis=0),1e-12)
    z=blocks.sum(0)
    null=np.max(abs(rng.choice([-1.,1.],size=(3999,len(blocks)))@blocks),axis=1)
    p=(1+(null[:,None]>=abs(z)).sum(0))/4000.
    return pd.DataFrame(dict(score=z,p_max=p),index=np.array(labels)[ok]).sort_values('score',key=abs,ascending=False)

if __name__=='__main__':
    f=signals()
    print('Intraday features',f.shape[1])
    sections=[]
    for label,lo,hi in [('early',0,BREAK),('recent',BREAK,N),('2025',1048,1309),('2026',1309,N)]:
        s=screen(f,lo,hi,lo+331)
        print(label,len(s),'tests',int((s.p_max<.05).sum()),'adjusted hits')
        print(s.head().round(4).to_string())
        sections.append(s.add_prefix(label+' '))
    result=pd.concat(sections,axis=1)
    print(result.loc['PHYSICAL_DEMAND negative intraday first / to close'])
    print(result.sort_values('2025 score',key=abs,ascending=False).head(10).round(3).to_string())
    result.to_csv(HERE/'intraday_scores.csv')
