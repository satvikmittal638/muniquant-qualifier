"""Timing falsification and publication versus tradable date tests for the two signals."""
from audit import *
from strategy import Strategy
from my_bot import history,CLOCK,STEPS,START_AT,Signals


def main():
    dates=D.date.dt.weekday.to_numpy()
    geo=G[::12]
    ret=1e4*(C[11::12]/P[::12]-1)
    for k in [-10,-5,-2,-1,0,1,2,5,10]:
        prior=np.roll(geo,k)
        use=(dates==1)&(np.arange(len(D))>=10)&(np.arange(len(D))<len(D)-10)
        print('geopolitical lag days, Tuesday contrast bp',k,round(ret[use&~prior].mean()-ret[use&prior].mean(),2))
    for k in [-12,-2,-1,0,1,2,12]:
        which=np.roll(M,k)&(I>=12)&(I<L-12)
        print('macro lag hours, n and bp',k,which.sum(),round((R-T*np.where(G,-3.5,13.5))[which].mean(),2))
    # Estimate first-day Tuesday risk assuming variance history is correct and there is no new macro surprise.
    var,price,opening=history()
    assert STEPS==len(CLOCK)==len(set(CLOCK))
    assert all(a[0]<b[0] for a,b in zip(CLOCK,CLOCK[1:]))
    assert CLOCK[0][1]=='Tue'
    for movement in [-.02,-.01,0,.01,.02]:
        s=Signals()
        s.snapshot(dict(step=-1,news=opening))
        target=s.tick(dict(step=0,mid=price*(1+movement),news=[],qualifier=dict(next_bar=CLOCK[1][0])),0)
        print('hypothetical opening move and position',movement,target)
    for drop in [False,True]:
        mask=~(T|inventory) if drop else np.ones(L,bool)
        for epoch in [year<2024,year>=2024]:
            vals=R[mask&M&epoch]-5
            print('skip Tuesdays and inventory, count, net bps, t',drop,len(vals),np.round(edge(vals),3))

if __name__=='__main__':
    main()
