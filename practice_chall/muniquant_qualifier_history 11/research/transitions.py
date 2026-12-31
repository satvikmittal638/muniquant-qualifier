"""Out-of-sample-style tests of the proposed secondary trades. Local simulation only."""
from collections import Counter
from math import floor
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind, wilcoxon
from deep_check import (Y, R, V, N, CORE, P, X, VW, BREAK, TEST, START, DATES,
                        HERE, LOT_T, COST, price, SEGMENTS, sim, yr)
from backtest import history, replay

day=np.arange(N)
prev=np.r_[False,CORE[:-1]]
event=~CORE & prev
other=~CORE & ~prev
lag=np.vstack((np.zeros(12),R[:-1]))
prior=lag[:,-1]
late=day>=BREAK
level=price.tolist()
sig=CORE.tolist()
after=event.tolist()

def describe():
    print('Daily moves as sums of hourly returns in basis points')
    for name,mask in [('early',~late),('recent',late),('2025',yr.eq(2025).values),
                      ('2026',yr.eq(2026).values),('middle',(day>=1226)&(day<TEST)),('last',day>=TEST)]:
        a=event&mask
        b=other&mask
        v=(~CORE)&mask
        print(name,'events',sum(a),'controls',sum(b),'mean dropping top 3',np.sort(Y[a])[:-3].mean().round(2))
        for target,label in [(Y,'day'),(R[:,0],'open'),(Y-R[:,0],'later')]:
            x,y=target[a],target[b]
            t=ttest_ind(x,y,equal_var=False)
            z=ttest_1samp(x,0)
            print(label, 'mean, control, difference, wins, Welch t/p, one-sample t/p, signed rank p',
                  np.round([x.mean(),y.mean(),x.mean()-y.mean(),(x>0).mean(),t.statistic,t.pvalue,
                            z.statistic,z.pvalue,wilcoxon(x).pvalue],5))
        print('lag 19 correlation',round(np.corrcoef(prior[v],Y[v])[0,1],4))
        # Joint regression on non-production days, with a 5-day cluster sandwich.
        hours=prior/50
        mat=np.column_stack((np.ones(N),prev,hours,(lag.sum(1)-prior)/100,np.sqrt(VW)/30))
        if name=='early':
            mat=np.column_stack((mat,X[:,1:5]))
        x=mat[v]
        y=Y[v]
        inv=np.linalg.inv(x.T@x)
        coef=inv@x.T@y
        score=np.zeros((N,mat.shape[1]))
        score[v]=x*(y-x@coef)[:,None]
        weeks=np.add.reduceat(score,np.arange(0,N,5),axis=0)
        std=np.sqrt(np.diag(inv@weeks.T@weeks@inv))
        print('joint coefficient and 5d SE on event, prior final hour per 50bp',coef[1:3].round(2),std[1:3].round(2))
    for grp in [lag.sum(1)>=0,lag.sum(1)<-50]:
        a=event&late&grp
        print('prior return subset n, day and open',sum(a),Y[a].mean().round(2),R[a,0].mean().round(2))
    for j in range(1048,1566):
        if j==1048 or DATES.iloc[j].quarter!=DATES.iloc[j-1].quarter:
            a=(DATES.dt.to_period('Q')==DATES.iloc[j].to_period('Q')).values&event
            print(DATES.iloc[j].to_period('Q'),sum(a),Y[a].mean().round(1),R[a,0].mean().round(1))

def trade(lo,hi,rule='base',weight=.5,clip=5,delay=0,fee=COST,first=True,threshold=50,
          allocation=.2,cap=.25,max_lots=5,forced=None,round_mode='budget',sizing=None):
    """Trade only after closed ticks. Delayed orders preserve signal duration, including the exit.
    budget scales requested fraction before rounding. Fixed-one ignores fractional scaling.
    Reversals execute at most clip lots per tick. An opposite sign closes a trade."""
    var=900.
    for j in range(max(0,lo-60),lo):
        var += 2/9*(V[j]-var)
    equity=START
    position=0
    path=np.zeros((hi-lo,12))
    entered=0
    waiting=[0]*delay
    counter=Counter()
    for j in range(lo,hi):
        mid=level[12*j if j==lo else 12*j-1]
        budget=equity/(LOT_T*mid*(1+COST))
        # A shared dictionary freezes daily sizing at baseline equity for attribution.
        if sizing is not None:
            budget=sizing.setdefault(j,budget)
        fractional=allocation*(900/max(var,1))**.75*budget
        limit=min(max_lots,floor(budget*cap))
        primary=min(round(fractional),limit)
        secondary=min(round(weight*fractional),limit)
        if round_mode=='lots':
            secondary=min(round(weight*primary),limit)
        elif round_mode=='one':
            secondary=min(1,limit)
        target=-primary if sig[j] else 0
        candidate=not sig[j] and (j!=lo or first)
        if candidate and rule=='schedule':
            target=int(forced[j]) * min(limit,1)
        if candidate and rule=='fade' and abs(prior[j])>threshold:
            target=secondary*(1 if prior[j]<0 else -1)
        if candidate and (after[j] if forced is None else forced[j]):
            if rule in ('day','open','rest','spare','after_decline','last_nonpositive'):
                target=secondary
                if rule=='spare':
                    target=min(target,max(0,5+position))
                if rule=='after_decline' and lag[j].sum()>=0:
                    target=0
                if rule=='last_nonpositive' and prior[j]>0:
                    target=0
        if candidate and rule=='day' and target:
            counter['rebound targets']+=1
            if abs(target-position)>5:
                counter['crosses five']+=1
        # The bot cannot submit before step 0. At the last tick liquidation is compulsory.
        for k in range(12):
            i=j*12+k
            before=equity
            if i>lo*12:
                want=target
                if not sig[j] and ((rule=='open' and k>=1) or (rule=='rest' and k==0)):
                    want=0
                if delay:
                    waiting.append(want)
                    want=waiting.pop(0)
                delta=max(-clip,min(clip,want-position))
                if delta:
                    cost=abs(delta)*LOT_T*level[i-1]*fee
                    counter['orders']+=(abs(delta)+4)//5
                    counter['fees']+=cost
                    equity-=cost
                    path.flat[(j-lo)*12+k-1]-=cost
                    if position==0 or (position+delta)*position<0:
                        entered+=1
                    position+=delta
                    before=equity
                equity+=LOT_T*position*(level[i]-level[i-1])
            if i+1==hi*12 and position:
                cost=abs(position)*LOT_T*level[i]*fee
                equity-=cost
                counter['orders']+=(abs(position)+4)//5
                counter['fees']+=cost
            path[j-lo,k]=equity-before
        var+=2/9*(V[j]-var)
    pnl=path.ravel()
    assert abs(pnl.sum()-(equity-START))<1.e-5
    hours=pnl/(START+np.r_[0,np.cumsum(pnl[:-1])])
    return hours.reshape(-1,12),dict(net=equity/START-1,sr=hours.mean()/hours.std(ddof=1),
                                    trades=entered,**counter)

variants={'baseline':{},'half instant':dict(rule='day',clip=40),'half staged':dict(rule='day'),
          '35% staged':dict(rule='day',weight=.35),'one lot':dict(rule='day',round_mode='one'),
          'rounded half':dict(rule='day',round_mode='lots'),'spare capacity':dict(rule='spare'),
          'open instant':dict(rule='open',clip=40),'open staged':dict(rule='open'),
          '09 onward':dict(rule='rest'),'fade 19':dict(rule='fade'),
          'after decline':dict(rule='after_decline'),'last hour down or flat':dict(rule='last_nonpositive'),
          '50% instant':dict(allocation=.5,cap=.90,max_lots=15,clip=40),
          '50% staged':dict(allocation=.5,cap=.90,max_lots=15)}
def compare():
    rng=np.random.default_rng(111)
    bars,headlines=history()
    for lo,hi in SEGMENTS.values():
        for delay,fee in [(0,COST),(1,COST),(0,COST*2)]:
            ref=replay(bars,headlines,lo,hi,delay=delay,fee=fee)
            actual=trade(lo,hi,delay=delay,fee=fee)[1]
            assert np.allclose([actual['net'],actual['sr'],actual['trades']],
                               [ref['ret'],ref['sharpe'],ref['count']],rtol=0,atol=1.e-9)
    print('Baseline verified in 15 comparisons')
    n=N-BREAK
    idx=(rng.integers(n,size=(5000,53,1))+np.arange(10)).reshape(5000,-1)[:,:n]%n
    results=[]
    for name,args in variants.items():
        row=dict(rule=name)
        for label,(lo,hi) in SEGMENTS.items():
            path,m=trade(lo,hi,**args)
            row[label]=m['sr']
            if label=='late':
                row.update(net=m['net'],trades=m['trades'],orders=m['orders'],cost=m['fees'])
                mu=path.mean(1)[idx].mean(1)
                sd=np.sqrt(((path**2).mean(1)[idx].mean(1)-mu**2)*(n*12)/(n*12-1))
                if name=='baseline':
                    ref_sr=mu/sd
                row['lo'],row['hi']=np.quantile(mu/sd-ref_sr,[.025,.975])
        for label,extra in [('late_lag',dict(delay=1)),('late_double',dict(fee=COST*2)),
                            ('last_lag',dict(delay=1)),('last_double',dict(fee=COST*2)),
                            ('last_no_seed',dict(first=False))]:
            row[label]=trade(TEST if label.startswith('last') else BREAK,N,**args,**extra)[1]['sr']
        results.append(row)
    report=pd.DataFrame(results)
    report.to_csv(HERE/'transition_replays.csv',index=False)
    print(report.round(5).to_string(index=False))
    for lo in [BREAK,1226,TEST]:
        print('staged',lo,trade(lo,N if lo!=1226 else TEST,rule='day')[1])
    for block in [BREAK,1056,1226,TEST]:
        print('block',block,[round(trade(block,block+170,**variants[k])[1]['sr'],5)
                             for k in ('baseline','half staged','open staged','fade 19')])
    print('weights for staged full-day long')
    for weight in [.1,.2,.25,.35,.5,.65,.75,1.]:
        print(weight,[round(trade(lo,hi,rule='day',weight=weight)[1]['sr'],5)
                      for lo,hi in [(0,BREAK),(BREAK,N),(1048,1309),(1309,N),(1226,TEST),(TEST,N)]])
    print('contrarian threshold sweep, staged')
    for th in [0,25,40,50,60,75,100]:
        print(th,[round(trade(lo,hi,rule='fade',threshold=th)[1]['sr'],5)
                  for lo,hi in [(0,BREAK),(BREAK,N),(1048,1309),(1309,N),(1226,TEST),(TEST,N)]])
    print('quarter deletions and monthly contributions, same historical sizing')
    paths=[trade(BREAK,N,**variants[k])[0] for k in ['baseline','half staged','open staged','fade 19']]
    q=DATES[late].dt.to_period('Q')
    for period in q.unique():
        sub=(q!=period).to_numpy()
        ratios=[p[sub].mean()/p[sub].std(ddof=1) for p in paths]
        print(period,'omitted',np.round(ratios,5),'half change',round(ratios[1]-ratios[0],5))
    for k in ['baseline','half staged','open staged','fade 19']:
        sequence=[trade(j,j+170,**variants[k])[1]['sr'] for j in range(BREAK,N-169)]
        print(k,'rolling 170 days',np.round(np.quantile(sequence,[0,.5,1]),5))

if __name__=='__main__':
    describe()
    compare()
