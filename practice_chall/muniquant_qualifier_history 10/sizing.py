"""Distinguish nominal Sharpe from sensitivity to energy news and execution."""
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
from backtest import (HOUR,YEAR,EP,EN,SHORT,NOON,CORE,LIVE,T,O,C,LOT,CAPITAL,FEE,BARS,HERE,
                      events,lag,roll,R,simulate,windows,streak)
from forensic import OPEN,EXTRA,RECENT,SIMPLE
from diagnostics import CUT,bootstrap

INTRA=EP.astype(int)-OPEN
NEG=events('ENERGY_COSTS','negative','intraday')
RULES={
    'Original':CORE,
    'Original resized':3*OPEN+INTRA+SHORT,
    'Noon 3/3/1':CORE+NOON,
    'Noon 3/3/0':3*EP+SHORT+NOON,
    'Noon 3/2/0':3*OPEN+2*INTRA+SHORT+NOON,
    'Noon 3/1/1':3*OPEN+INTRA+EN+SHORT+NOON,
    'Noon 3/1/0':3*OPEN+INTRA+SHORT+NOON,
    'Noon 2/1/0':2*OPEN+INTRA+SHORT+NOON,
    'Noon 3/0/0':3*OPEN+SHORT+NOON,
    'No energy':SHORT+NOON,
    'Final':LIVE,
}


def shock(target,multiplier):
    """Counterfactual P&L stress, no claim to simulate a new price process.

    Keep observed triggers, position paths, trade prices, turnover and fees.
    Replace each group's gross return mean by a specified multiple of itself.
    Apply the change to the net position, including overlapping streak exposure.
    """
    p=target[CUT:].copy()
    p[0]=0
    r=C[CUT:]/O[CUT:]-1
    for event in (OPEN.astype(bool),INTRA.astype(bool),EN):
        m=event[CUT:]
        r[m]+=(multiplier-1)*r[m].mean()
    pnl=LOT*O[CUT:]*(p*r-FEE*abs(p-lag(p)))
    pnl[-1]-=LOT*C[-1]*FEE*abs(p[-1])
    returns=pnl/(CAPITAL+lag(pnl.cumsum()))
    return returns.mean()/returns.std()


def run():
    print('Distinct energy bars and one-sided t tests vs 5 bp gross')
    for name,g in [('open',OPEN>0),('intraday',INTRA>0),('negative incl overlap',NEG),('negative exclusive',EN)]:
        for year in (2021,2024,2025,2026):
            x=SIMPLE[g&(YEAR>=year)]
            print(name,year,len(x),np.round([x.mean(),x.std(ddof=1),ttest_1samp(x,5,alternative='greater').pvalue],4))
    print('Half-year Sharpe in order from 2021')
    for p in [SHORT,streak(-1),OPEN,INTRA]:
        print(np.round([simulate(p,g[0],g[-1]+1).sharpe for i in range(2021,2027) for half in [True,False]
                        for g in [np.flatnonzero((YEAR==i)&((T.month<=6)==half))]],4))
    for span in [(YEAR>=2021)&(YEAR<2025),YEAR>=2025]:
        print('Two-hour gross fade by entry hour',
              [round(-lag(roll(R,2),-1)[span&(HOUR==j)&(lag(roll(R>0,3))==3)].mean(),2) for j in range(11,19)])
    print('Short parameter sensitivity early, recent, final, recent doubled')
    for n in [3,4]:
        for h in [2,3,4]:
            p=streak(1,n,h)
            print(n,h,np.round([simulate(p,72,CUT).sharpe,simulate(p,CUT).sharpe,
                          simulate(p,np.where(YEAR==2026)[0][0]).sharpe,simulate(p,CUT,fee=2*FEE).sharpe],5))
    out=[]
    for label,p in RULES.items():
        sr=simulate(p,CUT).sharpe
        assert np.isclose(sr,shock(p,1))
        w=windows(p)
        out.append(dict(name=label,all=simulate(p,72).sharpe,early=simulate(p,72,RECENT).sharpe,
            since24=simulate(p,RECENT).sharpe,since25=sr,last170=simulate(p,len(R)-BARS).sharpe,
            double=simulate(p,CUT,fee=FEE*2).sharpe,delayed=simulate(p,CUT,delay=1).sharpe,
            half=shock(p,.5),gone=shock(p,0),inverted=shock(p,-1),
            p10=w.sharpe.quantile(.10),p10_25=w.loc['2025':].sharpe.quantile(.10)))
    df=pd.DataFrame(out).set_index('name')
    print(df.round(5).to_string())
    df.to_csv(HERE/'sizing.csv',float_format='%.6f')
    for begin in [72,RECENT,CUT]:
        bs=bootstrap([simulate(RULES[k],begin).returns for k in ['Noon 3/3/1','Noon 3/1/0']])
        print(T[begin],'paired change, 95% interval and median',
              np.round(np.quantile(bs[:,1]-bs[:,0],[.025,.5,.975]),5))


if __name__=='__main__':
    run()
