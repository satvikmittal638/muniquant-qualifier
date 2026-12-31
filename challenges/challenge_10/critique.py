"""Retrospective component and execution audit. Only uses challenge 10 data."""
import numpy as np
import pandas as pd
from backtest import (LIVE, NOON, SHORT, RESIZED, PRIOR, O, T, FEE, HOUR, YEAR, HERE,
                      lag, simulate, large)
from extensions import (ENERGY, FOUR, PAST, CUT, RECENT, SIMPLE, bootstrap)
from scenarios import skip

long_noon=NOON.clip(min=0)
short_noon=NOON.clip(max=0)
extra=LIVE-RESIZED
changes=LIVE-lag(LIVE)
opening=(HOUR==8)
print('Five-lot changes')
for i in np.flatnonzero(abs(changes)==5):
    print(T[i-1],LIVE[i-1],T[i],LIVE[i])
    assert (LIVE[i-1],LIVE[i],HOUR[i])==(-2,3,8)
print('Hourly volatility (simple)',[(yr,round(SIMPLE[YEAR==yr].std(),2)) for yr in range(2021,2027)])
for start in [0,RECENT,CUT]:
    print('Period starts',T[start])
    for lots in (-1,-2,-3):
        r=-SIMPLE[start:][LIVE[start:]==lots]
        print(lots,'lots N, gross, naive t',len(r),round(r.mean(),2),round(r.mean()/r.std(ddof=1)*len(r)**.5,2))
    g=(short_noon<0)&(HOUR==12)&(T>=T[start])
    print('Noon short start, with C1, with C2, C2 anywhere in noon',
           g.sum(),sum(g&(SHORT<0)),sum(g&(extra<0)),sum(g&((extra+lag(extra,-1)+lag(extra,-2))<0)))
    print('Noon short gross by hour',np.round([-SIMPLE[lag(g,i)].mean() for i in range(3)],2))
parts={'Energy open':ENERGY*opening,'Energy intraday':ENERGY*~opening,
       'C1':SHORT,'C2':extra,'Long noon':long_noon,'Short noon':short_noon}
assert np.all(sum(parts.values())==LIVE)
skip_slow=ENERGY+NOON+skip(PAST>=60)
paths={'Connected':LIVE,'Skip slow':skip_slow,'Cap shorts at two':LIVE.clip(min=-2),
       'Before resizing and C2':PRIOR,'Resized without C2':RESIZED}
paths.update({'Remove '+name:LIVE-p for name,p in parts.items()})
paths.update(parts)
print('Noon long by year')
for y in range(2021,2027):
    ix=np.flatnonzero(YEAR==y)
    print(y,round(simulate(long_noon,ix[0],ix[-1]+1).sharpe,5))
rows=[]
for name,p in paths.items():
    row={'path':name}
    for label,a,b in [('full',0,None),('since24',RECENT,None),('since25',CUT,None),
                   ('2026',len(T)-3072,None),('26H1',len(T)-3072,np.argmax(T>='2026-07-01')),
                   ('last170',len(T)-2040,None)]:
        row[label]=simulate(p,a,b).sharpe
    for label,a in [('double24',RECENT),('double25',CUT)]:
        row[label]=simulate(p,a,fee=2*FEE).sharpe
    rows.append(row)
table=pd.DataFrame(rows).set_index('path')
print(table.round(5).to_string())
table.to_csv(HERE/'components.csv',float_format='%.6f')
for a in [0,72,RECENT,CUT]:
    names=list(paths)[:11]
    draws=bootstrap([simulate(paths[k],a).returns for k in names])
    print('Starting',T[a],'median, 95% interval and share above 0')
    for j,k in enumerate(names[1:],1):
        diff=draws[:,j]-draws[:,0]
        print(k,np.round(np.quantile(diff,[.5,.025,.975]),5),round(np.mean(diff>0),3))
    diff=draws[:,4]-draws[:,3]
    print('Resize before C2',np.round(np.quantile(diff,[.5,.025,.975]),5),round(np.mean(diff>0),3))

# Counterfactuals. Use only the historical 2024+ distribution and the same
# blocks as scenarios.py. Alternative volatility scales affect both signal
# magnitude and trading profitability, while the cost rate stays fixed.
from scenarios import timed_signals, shift, replay
from backtest import C, ND
rng=np.random.default_rng(1010)
ids=(rng.integers(RECENT//12, ND-9,(1000,17,1))*12+np.arange(120)).reshape(1000,-1)
summary=[]
for shock in ['zero_energy_and_long_noon','early_energy','minus4_energy','25bp','55bp']:
    out=[]
    for ix in np.array_split(ids,10):
        en=ENERGY[ix].copy()
        en[:,0]=0
        r=SIMPLE[ix].copy()
        if shock.endswith('bp'):
            r*=float(shock[:2])/SIMPLE[RECENT:].std()
        else:
            for w in [1,3]:
                recent=SIMPLE[(YEAR>=2024)&(ENERGY==w)].mean()
                early=SIMPLE[(YEAR>=2021)&(YEAR<=2023)&(ENERGY==w)].mean()
                target={'early_energy':early,'minus4_energy':-4,'zero_energy_and_long_noon':0}[shock]
                r[en==w]+=target-recent
            if shock=='zero_energy_and_long_noon':
                # Re-evaluate the morning after changing energy returns.
                # Shift only non-energy noon bars, by hour, so the pooled
                # conditional gross mean after three declines is zero.
                post=SIMPLE.copy()
                for w in [1,3]:
                    mask=(ENERGY==w)&(YEAR>=2024)
                    post[mask]-=post[mask].mean()
                past3=np.all(post.reshape(-1,12)[:,1:4]<0,axis=1)
                down=np.all(r.reshape(len(r),-1,12)[:,:,1:4]<0,axis=2)
                for h in [4,5,6]:
                    keep=past3&(YEAR[h::12]>=2024)&(ENERGY[h::12]==0)
                    r[:,h::12]-=post[h::12][keep].mean()*(down&(en[:,h::12]==0))
        c=C[-1]*np.cumprod(1+r/1e4,axis=1)
        o=shift(c,1)
        o[:,0]=C[-1]
        base,omit,scaled,noon=timed_signals(r)
        values={name:replay(target+en+noon,o,c) for name,target in
                [('Connected',base),('Skip slow',omit),('Volatility',scaled)]}
        out.append(pd.DataFrame(values))
    x=pd.concat(out)
    for key in x:
        summary.append(dict(scenario=shock,strategy=key,mean=x[key].mean(),p10=x[key].quantile(.1),
                            loss_rate=(x[key]<0).mean(),beat_connected=(x[key]>x.Connected).mean()))
stress=pd.DataFrame(summary)
print(stress.round(5).to_string(index=False))
stress.to_csv(HERE/'stress.csv',index=False,float_format='%.6f')
