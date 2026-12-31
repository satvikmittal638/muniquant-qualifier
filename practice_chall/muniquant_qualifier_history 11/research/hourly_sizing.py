"""Fit time-of-day risk on early prices. Test changing whole lots on the later days."""
import numpy as np
from deep_check import BREAK, N, TEST, CORE, V, VW, R, START, COST, LOT_T, price, sim

def schedule(profile, lo, hi, fee=COST, active=CORE):
    equity=START
    position=0
    actions=0
    capital=0.
    before=[]
    pnl=[]
    fees=0.
    for j in range(lo,hi):
        # Lock the daily lot budget at the same point as the production bot.
        entry=price[12*j] if j==lo else price[12*j-1]
        budget=equity/(entry*LOT_T*(1+COST))
        units=.2*budget*(900/VW[j])**.75
        for k in range(12):
            i=j*12+k
            if i>12*lo:
                target=0
                if active[j]:
                    cap=int(.25*equity/(price[i-1]*LOT_T*(1+COST)))
                    target=-min(5,cap,round(units*profile[k]))
                if position!=target:
                    cost=abs(target-position)*LOT_T*price[i-1]*fee
                    fees+=cost
                    equity-=cost
                    pnl[-1]-=cost
                    actions+=1
                    position=target
            before.append(equity)
            gain=position*LOT_T*(price[i]-price[i-1]) if i>12*lo else 0.
            capital+=abs(position)*LOT_T*price[i]/equity
            equity+=gain
            pnl.append(gain)
    if position:
        cost=abs(position)*LOT_T*price[-1 if hi==N else hi*12-1]*fee
        fees+=cost
        pnl[-1]-=cost
        equity-=cost
        actions+=1
    path=np.array(pnl)/before
    return path.reshape(-1,12),[equity/START-1,path.mean()/path.std(ddof=1),actions,fees,capital/len(path)]


def compare():
    risk=np.mean(R[:BREAK]**2/V[:BREAK,None],axis=0)
    coarse=risk.copy()
    for ix in (slice(1,4),slice(4,6),slice(6,None)):
        coarse[ix]=risk[ix].mean()
    profiles={'fixed':np.ones(12),'inverse vol':risk**-.5,'inverse variance':risk**-1,
              'four periods':coarse**-1,'skip 08':np.r_[0.,np.ones(11)]}
    # For the no-08 scenario the absolute size after 08 is unchanged.
    for name,profile in profiles.items():
        if name!='skip 08':
            profile/=profile.mean()
        print(name,profile.round(2))
        for lo,hi in [(BREAK,N),(1048,1309),(1309,N),(TEST,N)]:
            path,stats=schedule(profile,lo,hi)
            free=schedule(profile,lo,hi,fee=0.)[1]
            print(lo,hi,'net, Sharpe, orders, fees, mean exposure, frictionless Sharpe',
                  np.round([*stats,free[1]],5))
        if name=='fixed':
            true=sim(BREAK,N,details=True)[0]
            print('flat profile minus daily baseline, dynamic cap check',schedule(profile,BREAK,N)[1][1]-true.mean()/true.std(ddof=1))
    print('Stress by fractional reduction of the estimated 66.93 bp daily short edge, holding original positions fixed')
    path=sim(BREAK,N,details=True)[0]
    for lost in [0,.25,.5,.75,1,1.25]:
        # Recover the bar-by-bar gross exposure only on active days.
        # The slight drift in price and equity inside each day is ignored.
        stressed=path.copy()
        equity=START
        for k,day in enumerate(path):
            j=k+BREAK
            units=equity/(price[12*j-1]*LOT_T*(1+COST))
            lots=min(5,int(units*.25),round(units*.2*(900/VW[j])**.75))
            if CORE[j]:
                stressed[k]-=lost*(66.93/12)*1e-4*lots/units
            equity*=np.prod(1+day)
        print(lost,np.round([np.prod(1+stressed)-1,stressed.mean()/stressed.std(ddof=1)],5))

if __name__=='__main__':
    compare()
