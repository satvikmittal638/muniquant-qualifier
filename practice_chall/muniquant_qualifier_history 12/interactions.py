"""How robust is the improvement from removing the risk scaler to nearby parameters?"""
import numpy as np
from robustness import (N, lot_path, limit, year, coefficient, risk, factor, we, sharpe, recent, resample)
from critique import exact_pnl


def simulate(half,bps,adj,clips):
    beta=coefficient(250,half)
    rv=risk if adj else np.ones(N)
    z=lot_path(beta,rv,bps=bps)
    x=beta[we]*factor[we]
    z[we,0]=np.clip(np.rint(np.sign(x)*np.maximum(abs(x)-5,0)/
                  (bps*np.clip(.35+.65*rv[we],.65,1.5))),-5,5)
    return z if clips==2 else limit(z)


if __name__=='__main__':
    for clips in (1,2):
        masks=[year>0,year>=2024,recent,year==2026,np.arange(N)>=N-170]
        print('Orders',clips,'| full 2024-26 2025-26 2026 last170 | Sharpe difference after removing the scaler')
        for half in (40,50,60,70,80,100,120):
            result=[]
            for bps in range(18,29):
                scored=np.array([[sharpe(exact_pnl(simulate(half,bps,adj,clips),m)) for m in masks] for adj in (False,True)])
                result.append(scored[0]-scored[1])
            print(half,'positive count of 11',np.sum(np.array(result)>0,axis=0),'median',np.round(np.median(result,axis=0),5))
            if half==60:
                print('60d, denominator 23',np.round(result[5],5))
