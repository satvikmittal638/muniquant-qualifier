"""Check fixed-weight model averaging without selecting weights from returns."""
import numpy as np
from strength_audit import forecast, paths, scores, masks, exact_pnl, resample, sharpe
from robustness import year, factor, lot_path, risk, we, recent
from critique import N
from my_bot import history, live_strategy
from backtest import metrics


def pool():
    x=factor[None,:]
    slow=forecast(x,False)[0]
    quick=forecast(x,True)[0]
    bars=list(history())
    base=paths(x,False)[0]
    for k,b in [('Deployed',slow),('Bayesian',quick),('Equal-weight',(slow+quick)/2)]:
        for j,r in [('scaled',risk),('unscaled',np.ones(N))]:
            a=lot_path(b,r)
            daily=b*factor
            unit=23*np.clip(.35+.65*r,.65,1.5)
            a[we,0]=np.clip(np.rint(np.sign(daily[we])*np.maximum(abs(daily[we])-5,0)/unit[we]),-5,5)
            print(k,j,'SR',scores(a[None,:])[0].round(5),'full metrics',np.round(metrics(bars,a.ravel().tolist()),5))
            if k=='Equal-weight':
                for m in [masks[0],year>=2024,recent]:
                    diff=resample(exact_pnl(a,m))-resample(exact_pnl(base,m))
                    print(m.sum(),'95% vs deployed',np.quantile(diff,[.025,.975]).round(5))
                print('Yearly differences',np.round([sharpe(exact_pnl(a,year==k))-sharpe(exact_pnl(base,year==k)) for k in range(2020,2027)],5))

if __name__=='__main__':
    pool()
