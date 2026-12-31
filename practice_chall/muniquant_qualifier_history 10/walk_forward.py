"""Time-ordered checks. Candidate rules were proposed after inspecting the history."""
import numpy as np
import pandas as pd
from backtest import H,T,R,D,YEAR,BARS,ND,HERE,CORE,LIVE,SHORT,EP,EN,INV,FEE,lag,roll,simulate,morning
from diagnostics import CANDIDATES,CUT


def walk():
    # Each complete 170-day test starts flat and has its own initial capital.
    # Stop at the final historical close and count backwards.
    starts=range(ND%170+340,ND,170)
    rows=[]
    for i in starts:
        a=i*12
        train=a-2*BARS
        stop=a+BARS
        assert stop<=len(R)
        scores={name:simulate(p,train,a).sharpe for name,p in CANDIDATES.items()}
        winner=max(scores,key=scores.get)
        test=simulate(CANDIDATES[winner],a,stop)
        bot=simulate(LIVE,a,stop)
        rows.append(dict(first=T[a].date(),last=T[stop-1].date(),leader=winner,prior=scores[winner],
                         leader_test=test.sharpe,current=bot.sharpe,net=bot.net,trades=bot.trades,hit=bot.hit))
    out=pd.DataFrame(rows)
    print(out.round(4).to_string(index=False))
    out.to_csv(HERE/'walk_forward.csv',index=False,float_format='%.6f')

    # Fixed grid, a single fit on 2021-24, locked test from 2025 to the end.
    start=np.flatnonzero(YEAR>=2021)[0]
    for family,grid in [
        ('morning',{str(k):morning(k) for k in [0,.5,1,1.5,2]}),
        ('directional streak',{f'{k} lots':k*SHORT for k in [1]}),
        ('energy horizon',{str(k):1*(roll(EP,k)>0) for k in range(1,7)}),
        ('portfolio',CANDIDATES)]:
        train={label:simulate(p,start,CUT).sharpe for label,p in grid.items()}
        best=max(train,key=train.get)
        v=simulate(grid[best],CUT)
        print(family,best,'train',round(train[best],5),'later',round(v.sharpe,5),
              round(v.net,5),v.trades,round(v.hit,4))

    # Sensitivity of extreme moves to scale definitions and volume.
    volume=H.volume_lots.to_numpy()
    ratio=lag(volume)/np.maximum(1,lag(roll(volume,24))/24)
    for lookback in [24,48,96,240]:
        sig=pd.Series(lag(R)).rolling(lookback).std().to_numpy()
        for length in [1,3]:
            m=lag(roll(R,length))
            ext=abs(m)>1.5*sig*np.sqrt(length)
            after=-np.sign(m)*lag(roll(R,3),-2,np.nan)
            print('vol lookback',lookback,'move',length,'gross bp (full and recent low/high volume)',
                  [round(np.nanmean(after[ext&g&v]),2) for g in (YEAR>0,YEAR>=2025)
                   for v in (ratio<=1.96,ratio>1.96)])

    # At the close, check for mean reversion in the next session.
    late=lag(roll(R,3))[::12]
    for k in [1,2,3]:
        next_move=roll(R,k)[k-1::12]
        print('17-19 fade into',k,'bars',np.round([np.mean((-np.sign(late)*next_move)[a]) for a in
                                             (YEAR[::12]>=2021,YEAR[::12]>=2025)],2))
    for label,p in CANDIDATES.items():
        if label not in ['Current','Reduce solo positive to 2','Streak alone','Add morning']:
            continue
        pnl=simulate(p,CUT).returns.reshape(-1,12)
        top=np.argsort(pnl.sum(1))[-5:]
        rem=np.delete(pnl,top,axis=0)
        print(label,'excluding best 5 days',round(rem.mean()/rem.std(),5))


if __name__=='__main__':
    walk()
