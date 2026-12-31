"""Independent reconstruction of the second proposed analysis using challenge 10 only."""
import numpy as np
import pandas as pd

from backtest import (H,D,T,N,C,O,R,ND,HOUR,YEAR,HERE,FEE,LOT,CAPITAL,EP,EN,INV,SHORT,CORE,
                      lag,roll,simulate,windows)
from diagnostics import bootstrap,CUT

SIMPLE=(C/O-1)*1e4
PAST=(O/lag(O,3,np.nan)-1)*1e4
FUTURE=(lag(C,-2,np.nan)/O-1)*1e4
SIG=pd.Series(SIMPLE).rolling(24).std().shift().to_numpy()
Z=PAST/(np.sqrt(3)*SIG)
SIGNS=lag(roll(np.sign(SIMPLE),3))
SAME=abs(SIGNS)==3
OPEN=1*(EP&(HOUR==8))
SCALE=np.sqrt(252*12)
RECENT=np.flatnonzero(YEAR>=2024)[0]


def noon(hour=12,duration=3):
    return roll(np.where((HOUR==hour)&SAME,-np.sign(SIGNS),0),duration).astype(int)


def fade(k=.75,duration=3):
    return roll(np.where((HOUR==12)&(abs(Z)>=k),-np.sign(PAST),0),duration).astype(int)


EXTRA=noon()
PLUS=CORE+EXTRA


def full(p,start,stop=None,fee=FEE,delay=0):
    """Counterfactual full-cap sizing, ideal same-tick multi-clip fills."""
    end=len(p) if stop is None else stop
    pos=0
    nav=CAPITAL
    target=lag(p[start:end],delay)
    target[0]=0
    returns=[]
    actions=[]
    for j,side in enumerate(target):
        i=start+j
        before=nav
        if np.sign(pos)!=side:
            lots=side*min(20,int(nav//(O[i]*LOT*(1+side*fee))))
            actions.append((abs(lots-pos)+4)//5)
            nav-=abs(lots-pos)*O[i]*LOT*fee
            pos=lots
        nav+=pos*(C[i]-O[i])*LOT
        if i==end-1:
            nav-=abs(pos)*C[i]*LOT*fee
        returns.append(nav/before-1)
    return np.mean(returns)/np.std(returns)*SCALE,nav/CAPITAL-1,max(actions or [0])


def investigate():
    print('Streak double sort, counts and three-bar gross fade in bp')
    for g in [~SAME,SAME]:
        for i,j in zip([0,.5,1,1.5,2],[.5,1,1.5,2,100]):
            mask=g&np.isfinite(FUTURE)&(PAST!=0)&(abs(Z)>=i)&(abs(Z)<j)
            print(i,mask.sum(),round(np.mean((-np.sign(PAST)*FUTURE)[mask]),2))
    print('Hour of entry, non-streak correlation overall / early / recent / final two years')
    for h in range(8,20):
        print(h,np.round([np.corrcoef(PAST[g],FUTURE[g])[0,1] for span in
              [YEAR>0,YEAR<2025,YEAR>=2024,YEAR>=2025]
              for g in [(HOUR==h)&~SAME&span&np.isfinite(PAST+FUTURE)]],3))
    print('HAC regression on four lags and signed streak, Bartlett bandwidth 12 and 60')
    a=np.stack([np.ones(len(R)),*[lag(SIMPLE,j) for j in range(1,5)],np.sign(SIGNS)*SAME],axis=1)[4:-2]
    y=FUTURE[4:-2]
    b=np.linalg.lstsq(a,y,rcond=None)[0]
    score=a*(y-a@b)[:,None]
    bread=np.linalg.inv(a.T@a)
    for bw in [12,60]:
        v=score.T@score
        for k in range(1,bw+1):
            cross=score[k:].T@score[:-k]
            v+=(cross+cross.T)*(1-k/(bw+1))
        print(bw,'beta',b.round(4),'t',(b/np.diag(bread@v@bread)**.5).round(2))
    print('Volume and spread by hour')
    print(H.groupby(HOUR)[['volume_lots','avg_spread_usd']].mean().round(2).T)
    mask=(HOUR==9)&(YEAR>=2021)
    print('19-to-09 corr',np.corrcoef(lag(SIMPLE,2)[mask],SIMPLE[mask])[0,1])
    print('Noon fade gross bp by year')
    for p in [EXTRA,fade()]:
        g=(p!=0)&(HOUR==12)
        print(pd.Series(p[g]*FUTURE[g]).groupby(YEAR[g]).mean().round(2).to_dict())
        print('lag 0..3',np.round([(p[g]*lag(SIMPLE,-j)[g]).mean() for j in range(4)],2))
    p=N[(N.category=='ENERGY_COSTS')&(N.sentiment=='positive')].copy()
    p['idx']=T.get_indexer(p.tradable_from_bar)
    p=p[p.idx>=0]
    p['gross']=SIMPLE[p.idx]
    p['low']=O[p.idx]<2500
    print(p.groupby([p.timestamp.dt.year>=2024,'low']).gross.agg(['size','mean','sem']).round(2))
    recent=p[p.timestamp.dt.year>=2024]
    print('Quartiles',recent.groupby(pd.qcut(recent.strength,4)).gross.agg(['size','mean','sem']).round(2))
    print('Quarterly gross, unique tradable bars')
    g=EP&(YEAR>=2024)
    print(pd.Series(SIMPLE[g]).groupby(T[g].to_period('Q')).mean().round(2).to_dict())
    print('Unadjusted Welch split over 72 category by sentiment by horizon combinations')
    scores=[]
    for (cat,sent),group in N.groupby(['category','sentiment']):
        for h in [1,3,6,12]:
            idx=T.get_indexer(group.tradable_from_bar)
            idx=idx[(idx>=0)&(idx+h<=len(R))]
            val=(C[idx+h-1]/O[idx]-1)*1e4
            n=np.arange(100,len(val)-99)
            def halves(x):
                sm=x.cumsum()
                return sm[n-1],sm[-1]-sm[n-1]
            a,b=halves(val)
            aa,bb=halves(val*val)
            m=len(val)-n
            t=(b/m-a/n)/np.sqrt((aa-a*a/n)/(n-1)/n+(bb-b*b/m)/(m-1)/m)
            j=np.argmax(abs(t))
            scores.append((abs(t[j]),cat,sent,h,T[idx[n[j]]],n[j],a[j]/n[j],b[j]/m[j]))
    print(sorted(scores,reverse=True)[:3])


def compare():
    variants={'Streak noon':EXTRA,'Threshold noon':fade(),'Open energy':OPEN,
              'All positive':1*EP,'Inventory':1*(roll(INV,3)>0),
              'Streak and open':OPEN+EXTRA,'Threshold and open':OPEN+fade()}
    print('Full capital idealisation, annualised Sharpe at sqrt(3024), net and peak clips')
    for name,p in variants.items():
        print(name,np.round([full(p,a)[0] for a in [72,RECENT,CUT,len(R)-256*12]]+
              list(full(p,RECENT)[1:])+[full(p,RECENT,fee=2*FEE)[0],full(p,RECENT,delay=1)[0]],4))
    print('Threshold sensitivity, full sizing, 2021 onward')
    for k in [0,.5,.75,1,1.25,1.5]:
        print(k,np.round([full(fade(k,j),72)[0] for j in [1,2,3,4]],2))
    print('Fixed size deployable strategies, hourly Sharpe')
    variants.update({'Baseline':CORE,'Baseline + threshold':CORE+fade(),'Augmented':PLUS})
    rows=[]
    for name,p in variants.items():
        v=simulate(p,CUT)
        w=windows(p,RECENT//12)
        rows.append(dict(strategy=name,early=simulate(p,72,CUT).sharpe,recent=simulate(p,RECENT).sharpe,
                    last_two=v.sharpe,last_two_net=v.net,trades=v.trades,hit=v.hit,
                    doubled=simulate(p,CUT,fee=2*FEE).sharpe,lagged=simulate(p,CUT,delay=1).sharpe,
                    minimum=w.sharpe.min(),median=w.sharpe.median(),p10=w.sharpe.quantile(.10),
                    positive=(w.sharpe>0).mean(),mintrades=w.trades.min()))
    results=pd.DataFrame(rows)
    print(results.round(4).to_string(index=False))
    results.to_csv(HERE/'forensic_comparison.csv',index=False,float_format='%.6f')
    for i in [0,RECENT,CUT]:
        bs=bootstrap([simulate(p,i).returns for p in [CORE,PLUS]])
        print('Since',T[i], '95% bootstrap change',np.quantile(bs[:,1]-bs[:,0],[.025,.5,.975]).round(5))
    print('Exact daily circular shifts since 2024')
    for p in [EXTRA,fade(),OPEN,OPEN+EXTRA,CORE,PLUS]:
        target=p[RECENT:]
        n=len(target)//12
        sr=np.array([simulate(np.r_[np.zeros(RECENT),np.roll(target,12*i)],RECENT).sharpe for i in range(n)])
        print('SR',sr[0].round(4),'rank',int((sr>=sr[0]).sum()),'of',n)
    print('Noon streak by duration')
    for k in [1,2,3,4,5]:
        print(k,*[round(simulate(CORE+noon(duration=k),a,b).sharpe,4)
                  for a,b in [(72,CUT),(CUT,len(R))]])


if __name__=='__main__':
    investigate()
    compare()
