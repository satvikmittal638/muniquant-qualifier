"""Causal feature screen. One lot per candidate, day-block multiple testing."""
import numpy as np
import pandas as pd
from backtest import (H,N,T,O,C,R,YEAR,HOUR,ND,SIGMA,SHORT,EP,EN,INV,CORE,LOT,FEE,
                      lag,roll,events,morning,streak,simulate,HERE)

def targets():
    names,cols,family=[],[],[]
    def add(group,label,x):
        x=np.nan_to_num(x).astype(np.int8)
        if np.count_nonzero(x)<40 or not np.any(np.diff(x)):
            return
        names.append(label)
        cols.append(x)
        family.append(group)

    def hold(a,k):
        # Most recent trigger wins and expires after k bars.
        p=np.zeros(len(a))
        for j in reversed(range(k)):
            b=lag(a,j)
            p=np.where(b!=0,b,p)
        return p

    def previous(k):
        return lag(roll(R,k))
    hour=HOUR
    wd=T.dayofweek.to_numpy()
    s=np.sign(previous(1))
    cum=np.log(O/np.repeat(O[::12],12))*1e4
    yesterday=previous(12)[::12].repeat(12)
    volume=H.volume_lots.to_numpy()
    vr=lag(volume)/np.maximum(1,lag(roll(volume,24))/24)
    q=previous(3)/(SIGMA*np.sqrt(3))
    cool=SIGMA<lag(pd.Series(R).rolling(480).std().to_numpy())
    news=N.groupby('tradable_from_bar').size().reindex(T,fill_value=0).to_numpy()
    for sign in [-1,1]:
        for k in range(2,7):
            for j in [1,2,3,4]:
                it=streak(sign,k,j)
                add('streak',f'daily {sign} x{k} hold {j}',it)
                add('streak',f'continuous {sign} x{k} hold {j}',hold(-sign*(roll(s==sign,k)==k),j))
    for k in [1,2,3,4,6,12,24,60,120,240]:
        r=previous(k)
        z=r/(np.sqrt(k)*SIGMA)
        mean=pd.Series(O).rolling(k).mean().to_numpy()
        sd=pd.Series(O).rolling(k).std().to_numpy()
        boll=(O-mean)/np.maximum(sd,0.01)
        ew=pd.Series(lag(R)).ewm(alpha=1/k).mean()
        rsi=(ew/pd.Series(lag(abs(R))).ewm(alpha=1/k).mean()).to_numpy()
        for name,f,thresholds in [('move',z,[.5,1,1.5,2]),('band',boll,[1,1.5,2]),('RSI',rsi,[.4,.6,.8])]:
            for cut in thresholds:
                fade=np.where(abs(f)>=cut,-np.sign(f),0.)
                for j in [1,2,3,6]:
                    add('technical',f'{name} {k} >{cut} hold {j}',hold(fade,j))
        for j in [1,2,3,6]:
            add('lag',f'lag {k} hold {j}',hold(-np.sign(lag(R,k)),j))
    for k in [1,2,3,4,6]:
        for start in range(8,20):
            for j in [1,2,3,4]:
                for cut in [0,1,1.5]:
                    add('clock',f'fade {k}h at {start} hold {j} z{cut}',morning(cut,start,j,k))
    for j in [1,2,3,6,12]:
        for a in range(8,20):
            for label,b in [('hour',np.ones(len(R),bool)),('day move',np.sign(cum)),
                            ('prior day',np.sign(yesterday))]+[(f'weekday {day}',wd==day) for day in range(5)]:
                add('calendar',f'{label} at {a} hold {j}',hold(b*(hour==a),j))
    for k in [1,3,6,12]:
        z=previous(k)/(SIGMA*np.sqrt(k))
        for title,flag in [('lowvol',cool),('highvol',~cool),('high volume',vr>1.96),
                           ('low volume',vr<=1.96),('news',news>0),('quiet',news==0),
                           ('AM',hour<=13),('PM',hour>13),('streak',abs(roll(s,3))==3),
                           ('mixed',abs(roll(s,3))<3)]:
            for cut in [1,1.5,2]:
                for j in [1,3]:
                    add('filters',f'{title} fade {k} z{cut} hold {j}',hold(-np.sign(z)*flag*(abs(z)>cut),j))
    for cat in sorted(N.category.unique()):
        pos=events(cat,'positive')
        neg=events(cat,'negative')
        joint=pos|neg
        direction=pos.astype(int)-neg.astype(int)
        for label,sig in [('pos',pos),('neg',neg),('any',joint),('signed',direction)]:
            for w,flag in [('all',True),('intra',hour>8),('open',hour==8)]:
                for j in [1,2,3,6,12]:
                    add('news',f'{cat} {label} {w} hold {j}',hold(sig*flag,j))
            for title,flag in [('lowvol',cool),('highvol',~cool),('cluster',news>1),('solo',news==1),
                               ('prior up',s>0),('prior down',s<0),('3h up',q>0),('3h down',q<0),
                               ('agree',np.sign(q)==direction),('oppose',np.sign(q)*direction<0),
                               ('strong',T.isin(N.tradable_from_bar[(N.category==cat)&(N.strength>=.6)])),
                               ('repeat',lag(roll(joint,12))>0)]:
                for j in [1,3]:
                    add('news filter',f'{cat} {label} {title} hold {j}',hold(sig*flag,j))
        for k in [1,2,3,4,6,12,24,60]:
            for name,a in [('direction',np.sign(previous(k))),('count',np.sign(roll(s,k)))]:
                add('interaction',f'{cat} x {name} {k}',joint*a)
                add('interaction',f'{cat} signed x {name} {k}',direction*a)
        for other in sorted(N.category.unique()):
            if cat==other:continue
            prior=lag(roll(events(other),12))>0
            add('pair',f'{other} before {cat}',prior*joint)
            add('pair',f'{other} before signed {cat}',prior*direction)
    # Do not count identical position paths more than once.
    seen=set()
    keep=[]
    for i,col in enumerate(cols):
        key=col.tobytes()
        if key not in seen:
            keep.append(i)
            seen.add(key)
    return pd.DataFrame({'family':np.array(family)[keep],'candidate':np.array(names)[keep]}),np.stack([cols[i] for i in keep],axis=1)


def daily(p):
    gross=[]; cost=[]
    for a in np.array_split(p,32,axis=1):
        gross.append((a*((C-O)*LOT)[:,None]).reshape(ND,12,-1).sum(1))
        cost.append((np.abs(np.diff(a,axis=0,prepend=np.zeros_like(a[:1])))*
                     (O*LOT*FEE)[:,None]).reshape(ND,12,-1).sum(1))
    return np.hstack(gross),np.hstack(cost)


def blocks(d, span=10):
    return np.add.reduceat(d,np.arange(0,len(d),span),axis=0)


def max_test(d, reps=3000):
    # Wild sign randomisation at the block level, preserving cross-strategy dependence.
    b=blocks(d)
    z=b/np.maximum(np.linalg.norm(b,axis=0),1e-9)
    null=np.random.default_rng(1026).choice([-1.,1.],(reps,len(b)))@z
    peak=np.max(np.abs(null),axis=1)
    t=z.sum(0)
    adj=(1+reps-np.searchsorted(np.sort(peak),abs(t)))/(reps+1)
    return t,adj


def scan():
    df,p=targets()
    gross,cost=daily(p)
    print(len(df),'distinct candidates')
    for tag,start,end in [('early',2020,2024),('recent',2024,2025)]:
        mask=(YEAR[::12]>=start)&(YEAR[::12]<=end)
        t,adj=max_test(gross[mask])
        orientation=np.where(t<0,-1,1)
        net=gross*orientation-cost
        b=blocks(net[mask])
        z=b.sum(0)/np.maximum(np.linalg.norm(b,axis=0),1e-9)
        df[tag+'_gross']=t
        df[tag+'_adjusted']=adj
        df[tag+'_net']=z
        winners=df.groupby('family')[tag+'_net'].idxmax()
        print(f'Fit through {end}, then replay {end+1} onward')
        for i in winners:
            pt=p[:,i]*orientation[i]
            a=np.where(YEAR>end)[0][0]
            v=simulate(pt,a)
            print(f"{df.family[i]:12} {df.candidate[i]:43} gross {t[i]:5.2f} adj {adj[i]:.4f} net {z[i]:5.2f} later SR {v.sharpe:7.4f} n {v.trades}")
    df.to_csv(HERE/'screen.csv',index=False,float_format='%.6g')


if __name__=='__main__':
    scan()
