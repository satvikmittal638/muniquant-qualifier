"""Challenge 12 only. Test new signals against the strongest known effects.

Candidate positions have access only to data available at each open. Residual
returns are diagnostic outcomes, never inputs to a position or to reported P&L.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from verify import n, d, h, op, cl, r, hour, dow, year, tu, we, analyst, supply, production

ROOT = Path(__file__).resolve().parent
N = len(d)
tags = n.category.str[:3] + '_' + n.window.str[:3] + '_' + n.sentiment.str[0]
idx = h.index
train = (year >= 2020) & (year <= 2023)
valid = year == 2024
recent = year >= 2025
u = np.arange(N)
lr = 10000*np.log(cl/op)
scale = lr[train].std(axis=0)
rv = ((lr/scale)**2).mean(axis=1)
volume = h.volume_lots.values.reshape(N, 12)
spr = h.avg_spread_usd.values.reshape(N, 12)
names = ['Mon','Tue','Wed','Thu','Fri']


def pivot(values, agg):
    return n.assign(tag=tags).pivot_table(index='tradable_from_bar', columns='tag',
        values=values, aggfunc=agg, fill_value=0).reindex(idx, fill_value=0)


num = pivot('strength', 'size')
strength = pivot('strength', 'sum')
big = num.columns[num.loc[train.repeat(12)].sum() > 300]
prod = strength['PRO_pre_n'].values.reshape(N,12)[:,0]
factor = np.where(production, .20+prod, -.30)


def lag(z, k=1):
    return np.concatenate([np.zeros(k), z[:-k]])


def ema(z, span=8):
    return pd.Series(z).ewm(span=span, adjust=False).mean().values


def strip_known(move):
    # Descriptive nuisance regression performed separately by year. Includes
    # full-day Wed labels for attribution only. Never used to place trades.
    cols = [np.ones_like(move), production[:,None]/12, prod[:,None]/12,
            (tu & supply)[:,None]/12, (tu & ~supply)[:,None]/12,
            (we & (analyst==20))[:,None]*(hour>8)/11,
            (we[:,None] & (hour>=analyst[:,None]))/np.maximum(1,20-analyst[:,None]),
            (we[:,None] & (hour==19) & (analyst[:,None]<20))*1.]
    X = np.stack(np.broadcast_arrays(*cols),axis=-1)
    res = np.zeros_like(move)
    for y in np.unique(year):
        mask = year==y
        z = X[mask].reshape(-1,len(cols))
        residual = move[mask].ravel() - z @ np.linalg.lstsq(z,move[mask].ravel(),rcond=None)[0]
        res[mask] = residual.reshape(-1,12)
    return res


def rules():
    # Signed one-lot exposures, discretized before evaluating returns.
    vol = lag(ema(rv))
    active = {'All':np.ones(N,dtype=bool),**{k:dow==i for i,k in enumerate(names)}}
    active.update({'Prod':production,'NoProd':~production,
                   'Hot':vol>1.2,'Cool':vol<.8})
    groups = list(active)
    dd = lr.sum(axis=1)
    size = d.volume_lots.to_numpy()
    attrs = {'volume': size, 'spread': spr.mean(axis=1),
             'range': (d.high/d.low-1).to_numpy(), 'realized variance':rv,
             'efficiency':abs(dd)/np.maximum(abs(lr).sum(axis=1),1),
             'last-hour share':volume[:,-1]/size,
             'closes near high':((d.close-d.low)/(d.high-d.low)).to_numpy()}
    prior = {'morning':lag(lr[:,:4].sum(axis=1)), 'late':lag(lr[:,8:].sum(axis=1)),
             'last':lag(lr[:,-1]),'opening':lag(lr[:,0])}
    for key,x in attrs.items():
        prior[key] = lag(x-ema(x,20))
    for k in (1,2,3,5,10,20,60):
        prior[f'{k}d return'] = lag(pd.Series(dd).rolling(k).sum().fillna(0).values)
        prior[f'{k}d same weekday'] = lag(dd,5*k)
    for tag in big:
        events=num[tag].values.reshape(N,12)
        power=strength[tag].values.reshape(N,12)
        present=events.sum(axis=1)>0
        for k in [1,2,3,5]:
            prior[f'{tag} absent {k}d ago'] = lag(~present,k)
        prior[f'{tag} double'] = lag(events.sum(axis=1)>=2)
        prior[f'{tag} strength'] = lag(power.sum(axis=1)-.5*events.sum(axis=1))
        if '_int_' not in tag:
            prior[f'{tag} missing'] = ~present
            prior[f'{tag} double today'] = events.sum(axis=1)>=2
            prior[f'{tag} strong'] = present*(power[:,0]>.65)
            prior[f'{tag} weak'] = present*(power[:,0]<.35)
            prior[f'{tag} onset'] = present*(lag(present)==0)
            prior[f'{tag} repeat'] = present*(lag(present)>0)
            prior[f'{tag} gap'] = ~present*(lag(present)==0)
    for category in sorted(n.category.str[:3].unique()):
        cols = [key for key in num if key.startswith(category) and '_int_' not in key]
        signed = sum(strength[key].to_numpy()*(1 if key.endswith('_p') else -1) for key in cols)
        prior[f'{category} overnight net'] = signed.reshape(N,12)[:,0]
    # Aggregate shape of messages available before the open.
    total = num.sum(axis=1).values.reshape(N,12)
    sign = np.array([1 if key.endswith('_p') else -1 for key in num])
    sent = (num.values@sign).reshape(N,12)
    net = (strength.values@sign).reshape(N,12)
    prior['crowding'] = total[:,0]-7
    prior['surprise'] = total[:,0]-lag(ema(total[:,0],20))
    prior['agreement'] = np.where(abs(sent[:,0])>=3,net[:,0],0)
    prior['density'] = (num.values>0).sum(axis=1).reshape(N,12)[:,0]-6
    for field,v in prior.items():
        z=np.sign(np.asarray(v,dtype=float))
        for name,cond in active.items():
            yield f'Open | {field} | {name}', z[:,None]*cond[:,None]*np.ones(12)
        for key,mask in [('open 2',hour<10),('last 3',hour>=17)]:
            yield f'Open | {field} | {key}', z[:,None]*mask
    for tag in num:
        if '_int_' not in tag:
            continue
        ev=num[tag].to_numpy().reshape(N,12)
        power=strength[tag].to_numpy().reshape(N,12)
        first=(ev>0)&(ev.cumsum(axis=1)==ev)
        held=np.maximum.accumulate(first,axis=1)
        for j,cond in active.items():
            for text,base in [('first',first),('until close',held),
                              ('late to close', np.maximum.accumulate(first&(hour>=16),axis=1)),
                              ('late at close', np.maximum.accumulate(first&(hour>=17),axis=1)&(hour==19)),
                              ('strong',np.maximum.accumulate(first&(power>.6),axis=1)),
                              ('no news yet',~held&(hour>=14))]:
                yield f'Intraday | {tag} {text} | {j}', base*cond[:,None]
    pre = [key for key in big if '_int_' not in key]
    for i,a in enumerate(pre):
        for b in pre[i+1:]:
            aa=strength[a].to_numpy().reshape(N,12)[:,0]
            bb=strength[b].to_numpy().reshape(N,12)[:,0]
            both=(aa>0)&(bb>0)
            for label,z in [('stronger',np.sign(aa-bb)*both),('xor',(aa>0)^(bb>0)),
                            ('both',both),('combined',both*(aa+bb>1.2))]:
                for j in groups[:6]:
                    yield f'Pair | {a} {b} {label} | {j}', (z*active[j])[:,None]*np.ones(12)
    # Cross-session/within-session momentum and liquidity. All windows end
    # immediately BEFORE the entry hour. Past bars only.
    zvol=volume/volume[train].mean(axis=0)
    zspr=spr/spr[train].mean(axis=0)
    for k in (1,2,3,4,6,8,10,11):
        cum=lr[:,:k].sum(axis=1)
        last=lr[:,k-1]
        direction=np.sign(cum)
        busy=zvol[:,:k].mean(axis=1)>1
        wide=zspr[:,:k].mean(axis=1)>1
        noisy=(lr[:,:k]**2/scale[:k]**2).mean(axis=1)>1
        jump=abs(cum)>np.linalg.norm(scale[:k])
        stale=(np.abs(lr[:,:k])<1).any(axis=1)
        unanimous=abs(np.sign(lr[:,:k]).sum(axis=1))==k
        trend=(np.sign(last)==direction)
        signals={'net move':direction,'last move':np.sign(last),'jump':direction*jump,
                 'all same sign':direction*unanimous,'reversal':direction*~trend,
                 'busy':busy*direction,'quiet':~busy*direction, 'wide':wide*direction,
                 'volatile':noisy*direction,'stale':stale*direction,'midday skew':np.sign(cum-2*last),
                 'news flow':np.sign(net[:,1:k+1].sum(axis=1)),
                 'news conflict':direction*(net[:,:k+1].sum(axis=1)*direction<0),
                 'with production':direction*production,'no production':direction*~production,
                 'calendar strength':direction*np.sign(lag(dd,5))}
        for key,z in signals.items():
            for j in groups[:6]:
                for duration,mask in [('one',hour==8+k),('rest',hour>=8+k)]:
                    yield f'Path | {8+k} {key} {duration} | {j}', (z*active[j])[:,None]*mask
    for k in [2,3,4,5,6,8,10,12,15,20,21,22,30,40,60,63]:
        for j in range(k):
            yield f'Cycle | {k} phase {j}', (u%k==j)[:,None]*np.ones(12)


def samples():
    seen=set()
    for label,z in rules():
        a=z.astype(np.int8)
        used=(a[train]!=0).any(axis=1)
        if used.sum()<30:
            continue
        # Deduplicate identical positions on discovery data only.
        key=a[train].tobytes()
        if key in seen:
            continue
        seen.add(key)
        yield label,a


def search(reps=3999):
    from threadpoolctl import threadpool_limits
    resid=strip_known(lr)
    labels, test, gross, drag = [], [], [], []
    for label,a in samples():
        labels.append(label)
        test.append((a*resid).sum(axis=1))
        gross.append((a*(cl-op)*25).sum(axis=1))
        # Flat overnight for standalone tests. Include exit at current close.
        drag.append(.00025*25*((np.abs(np.diff(a,axis=1,prepend=0))*op).sum(axis=1)
                              +abs(a[:,-1])*cl[:,-1]))
    test,gross,drag=map(lambda a:np.array(a).T,(test,gross,drag))
    df=pd.DataFrame(index=labels)
    def score(x,mask):
        weeks=(u[mask]+3)//5 # index 0 is Thu
        x=np.add.reduceat(x[mask],np.r_[0,np.flatnonzero(np.diff(weeks))+1],axis=0)
        return x/np.maximum(1e-6,np.linalg.norm(x,axis=0))
    w=score(test,train)
    z=w.sum(axis=0)
    direction=np.sign(z)
    df['discovery_z']=z
    df['direction']=direction
    rng=np.random.default_rng(12012)
    # Common signs for each week preserve cross-rule correlation and the
    # clustering of all trades in the same week. Two-sided selection.
    with threadpool_limits(limits=1):
        null=np.concatenate([np.abs(rng.choice([-1.,1.],size=(min(100,reps-i),len(w)))@w).max(axis=1)
                             for i in range(0,reps,100)])
    df['adjusted_p']=(1+(null[:,None]>=abs(z)).sum(axis=0))/(1+reps)
    print(len(z),'distinct rules; 95% family cutoff',round(np.quantile(null,.95),3))
    for k,mask in [('train',train),('validation',valid),('recent',recent),('final',year==2026)]:
        df[k+'_z']=direction*score(test,mask).sum(axis=0)
        df[k+'_net_usd']=(gross[mask]*direction-drag[mask]).sum(axis=0)
    df=df.sort_values('train_z',ascending=False)
    df.index.name='rule'
    df.to_csv(ROOT/'feature_scan.csv',float_format='%.6f')
    print(df[['train_z','adjusted_p','validation_z','recent_z','train_net_usd','validation_net_usd','recent_net_usd']].head(12).round(2).to_string())
    print('Discovery >= 3, passing family, positive in both follow-ups',
          (df.train_z>=3).sum(),(df.adjusted_p<=.05).sum(),
          ((df.train_z>=3)&(df.validation_net_usd>0)&(df.recent_net_usd>0)).sum())
    print('95th percentile discovery slice vs follow-up')
    top=df.head(int(len(df)*.05))
    print(top[['validation_z','recent_z','recent_net_usd']].mean())


if __name__=='__main__':
    search()
