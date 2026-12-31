"""Evaluate the follow-up hypotheses against the resized bot including the noon trade."""
import numpy as np
import pandas as pd
from backtest import (O,C,H,ND,N,T,YEAR,HOUR,R,LOT,CAPITAL,FEE,EP,SHORT,NOON,HERE,lag,
                      roll,simulate,windows,events)
from forensic import PAST,SIG,SIMPLE,OPEN,CUT,RECENT
from diagnostics import bootstrap
from screen import max_test

ENERGY=OPEN*2+EP
BASE=ENERGY+SHORT+NOON
THREE=(HOUR>=11)&(HOUR<=18)&(lag(roll(R>0,3))==3)
FOUR=THREE&(HOUR>=12)&(lag(roll(R>0,4))==4)
AFTER=1e4*(lag(C,-1,np.nan)/O-1)
NEWS=T.isin(N.tradable_from_bar)


def hold2(x):
    return np.maximum(x,lag(x))


def boost(minimum):
    return BASE-hold2((FOUR&(PAST>=minimum)).astype(int))


def tier(minimum):
    return ENERGY+NOON-hold2((THREE&(PAST>=minimum))*(1+FOUR.astype(int)))


def dynamic(span):
    w=pd.Series(SIMPLE[EP]-5).ewm(span=span,adjust=False).mean().shift().fillna(0)
    p=SHORT+NOON
    p[EP]+=np.rint(np.clip(w/5,0,1)*ENERGY[EP]).astype(int).to_numpy()
    return p


def tier_tests():
    for flag in [THREE,THREE&~FOUR,FOUR]:
        print('Gross fade by 3-bar size, total, 21-24, 25-26')
        for lo,hi in [(0,40),(40,60),(60,80),(80,100),(100,120),(120,1000)]:
            g=flag&(PAST>lo)&(PAST<=hi)
            print(lo,hi,g.sum(),np.round([-AFTER[g&a].mean() for a in
                    [YEAR>0,(YEAR>=2021)&(YEAR<=2024),YEAR>=2025]],2))
    print('Gross size comparison of four rising bars, by year')
    for i in range(2021,2027):
        print(i,[(g.sum(),round(-AFTER[g].mean(),1)) for g in
              [FOUR&(YEAR==i)&(PAST<60),FOUR&(YEAR==i)&(PAST>=60)]])
    # Search correction for large versus small rallies. Aggregate overlapping
    # outcomes within 10-day blocks. No adjustment for unrecorded prior searches.
    names=[]; paths=[]
    for length in [3,4,5]:
        for k in [2,3,4]:
            for threshold in range(30,81,5):
                for j in [1,2,3]:
                    g=(HOUR>=8+length)&(HOUR<=20-j)&(lag(roll(R>0,length))==length)
                    large=lag(roll(R,k))>=threshold
                    if min(sum(g&large),sum(g&~large))<30:
                        continue
                    actual=lag(roll(R,j),1-j)
                    diff=((g&large)/sum(g&large)-(g&~large)/sum(g&~large))
                    paths.append((-diff*(actual-np.mean(actual[g]))).reshape(-1,12).sum(1))
                    names.append((length,k,threshold,j))
    z,p=max_test(np.stack(paths,axis=1))
    print('Block sign max test over',len(names),'size contrasts')
    for i in [names.index((4,3,60,2)),np.argmax(abs(z))]:
        print(names[i],round(z[i],3),round(p[i],4))
    print('Confirm or reject alternative filters')
    newsfree=lag(roll(NEWS,3))==0
    for g in [THREE&newsfree,THREE&~newsfree,THREE&(roll(NEWS,4)==0),THREE&(PAST>=60),FOUR&(PAST>=60)]:
        print('gross bp',g.sum(),np.round([-AFTER[g&s].mean() for s in [YEAR>0,YEAR<=2024,YEAR>=2025]],2))
    for g in [EP&(HOUR>=15),EP&(HOUR>8)&(HOUR<15)]:
        print('Afternoon/morning 24-26',sum(g&(YEAR>=2024)),round(SIMPLE[g&(YEAR>=2024)].mean(),2))
    simultaneous=T.isin(N[N.category!='ENERGY_COSTS'].tradable_from_bar)
    for g in [(OPEN>0)&simultaneous,(OPEN>0)&~simultaneous]:
        print('Other category at open 24-26',sum(g&(YEAR>=2024)),round(SIMPLE[g&(YEAR>=2024)].mean(),2))
    for g in [THREE&(SIMPLE<-20),THREE&(SIMPLE>=-20)&(SIMPLE<0),THREE&(SIMPLE>=0)]:
        print('Second bar after first win or loss',round(-lag(SIMPLE,-1)[g&(YEAR>=2025)].mean(),2))
    print('Overnight check')
    signs=N.assign(sign=np.where(N.sentiment=='positive',1,-1)).groupby('tradable_from_bar').sign.sum().reindex(T,fill_value=0).to_numpy()
    for f in [NEWS,NEWS&(abs(SIMPLE)>1.5*SIG),NEWS&(signs*SIMPLE<0)]:
        a=(HOUR==8)&f
        ret=lag(roll(R,3),-3)
        print([(sum(g),round(np.corrcoef(SIMPLE[g],ret[g])[0,1],3),
             round(np.mean(-np.sign(SIMPLE[g])*ret[g]),2)) for g in [a&(YEAR<=2024),a&(YEAR>=2025)]])


def comparisons():
    alternatives={'Resized':BASE,'Tier flat':tier(0),'Tier 60':tier(60),'Fourth 60':boost(60),
                  'Fourth 1 sigma':boost(np.sqrt(3)*SIG),'Fourth 2 hourly sigma':boost(2*SIG),
                  'Fourth adaptive':boost(np.maximum(60,1.5*SIG))}
    for t in range(30,81,5):
        alternatives[f'Tier {t}']=tier(t)
        alternatives[f'Fourth {t}']=boost(t)
    for span in [10,20,30,60,90]:
        alternatives[f'EWMA {span}']=dynamic(span)
    for title,mask in [('no news',lag(roll(NEWS,3))==0),('no energy',lag(roll(EP,3))==0),
                       ('no bullish supply',lag(roll(events('SUPPLY_DISRUPTION','positive'),3))==0),
                       ('no volume spike',lag(H.volume_lots.to_numpy())<lag(roll(H.volume_lots,24))*2.6/24)]:
        alternatives[title]=NOON+ENERGY-hold2((THREE&mask).astype(int))
    alternatives['afternoon only']=BASE-(EP&(HOUR>8)&(HOUR<15))
    alternatives['skip solo open']=BASE-3*OPEN*(~T.isin(N[N.category!='ENERGY_COSTS'].tradable_from_bar))
    # Fit a proportional gross response to volatility on early events only.
    early=THREE&(YEAR<=2024)&(YEAR>=2021)
    beta=-np.dot(SIG[early],AFTER[early])/np.dot(SIG[early],SIG[early])
    sigma=np.nan_to_num(SIG,nan=40).clip(10,100)
    print('Estimated bp per hourly sigma',beta)
    for title,weights in [('direct',sigma/40),('inverse',40/sigma),
                          ('cost adjusted',np.maximum(beta*sigma-5,0)/sigma**2*1600/max(.01,40*beta-5))]:
        alternatives[title]=ENERGY+NOON-hold2(np.clip(np.rint(weights*THREE),0,2).astype(int))
    rows=[]
    for label,p in alternatives.items():
        early=simulate(p,72,CUT)
        later=simulate(p,CUT)
        rows.append(dict(name=label,early=early.sharpe,recent=simulate(p,RECENT).sharpe,
            later=later.sharpe,year26=simulate(p,len(p)-3072).sharpe,last170=simulate(p,len(p)-2040).sharpe,
            double=simulate(p,CUT,fee=2*FEE).sharpe,delay=simulate(p,CUT,delay=1).sharpe,
            p10=windows(p,CUT//12).sharpe.quantile(.1)))
    results=pd.DataFrame(rows).set_index('name')
    print(results.round(4).to_string())
    results.to_csv(HERE/'extensions.csv',float_format='%.6f')
    for begin in [72,RECENT,CUT]:
        bs=bootstrap([simulate(alternatives[label],begin).returns for label in ['Resized','Tier 60','Fourth 60','EWMA 30']])
        print('Bootstrap vs resized',T[begin],np.quantile(bs-bs[:,:1],[.025,.5,.975],axis=0).round(4))
    print('Annual SR for single extra lot after four large rises')
    print([round(simulate(boost(60),g[0],g[-1]+1).sharpe,4)
           for i in range(2021,2027) for g in [np.flatnonzero(YEAR==i)]])


def regime():
    # Bootstrap only energy-event observations, not the whole market process.
    # Preserve the actual open/intraday pattern for each sampled 170-day path.
    rng=np.random.default_rng(10)
    paths=2000
    ix=np.flatnonzero(EP)
    start=rng.integers(CUT//12,ND-169,size=paths)*12
    k=np.searchsorted(ix,start)
    loc=k[:,None]+np.arange(100)
    ids=ix[np.minimum(loc,len(ix)-1)]
    days=(ids-start[:,None])//12
    valid=(days<170)&(loc<len(ix))
    print('Observed positive energy counts in sampled windows',np.quantile(valid.sum(1),[0,.5,1]))
    old=np.zeros_like(ids,dtype=float)
    for opening in [True,False]:
        hits=(HOUR[ids]==8)==opening
        pool=SIMPLE[(YEAR>=2021)&(YEAR<=2022)&EP&((HOUR==8)==opening)]
        old[hits]=rng.choice(pool,size=hits.sum())
    for span in [10,20,30,60,90]:
        seed=pd.Series(SIMPLE[EP]-5).ewm(span=span,adjust=False).mean().iloc[-1]
        for day in [0,40,85,170]:
            y=np.where(days>=day,old,SIMPLE[ids])-5
            mu=np.full(paths,seed)
            scale=np.empty_like(y)
            for i in range(y.shape[1]):
                scale[:,i]=np.clip(mu/5,0,1)
                mu+=2/(1+span)*(y[:,i]-mu)
            late=valid&(days>=day)
            early=valid&~late
            subset=late if day<170 else early
            first=subset&(np.cumsum(subset,axis=1)<=25)
            cut=np.any(first&(scale<=.5),axis=1).mean()
            pct=scale[subset].mean()
            print('span/day/seed/cut25/exposure',span,day,*np.round([seed,cut,pct],3))


if __name__=='__main__':
    tier_tests()
    comparisons()
    regime()
