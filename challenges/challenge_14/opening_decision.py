"""How dependent is the opening-hour change on the observed first-hour drift?"""
from forecast_models import *
from scipy.stats import ttest_1samp
from variants import TONNES,START


def main():
    a,qa=sessions(policy(Case()),Case())
    b,qb=sessions(policy(Case(delay=True)),Case(delay=True))
    index=STARTS[:,None]+np.arange(BARS)
    mask=(T&G&(hour==8))[index]
    dqa=qb-qa
    print('exposure changed, at open and after',sum((dqa[mask]!=0)),sum((dqa[~mask]!=0)))
    print('mean opening positions',qa[mask].mean(),qb[mask].mean())
    print('first and later P&L change in equity bp',(b-a)[mask].sum()*10000,(b-a)[~mask].sum()*10000)
    short=(T&G&(hour==8))&(I>=STARTS[0])
    x=R[short]
    u=R.reshape(-1,12)[short[::12],1:].mean(1)
    print('n, open bp, later, paired 95% CI',len(x),x.mean(),u.mean(),ttest_1samp(x-u,0).confidence_interval())
    print('average changes by calendar year, scaled pooled score')
    sr=lambda z:z.mean()/z.std()*MULT
    for yr in range(2020,2027):
        here=year[index]==yr
        if here.any():
            print(yr,round(sr(b[here])-sr(a[here]),4),round(sr(b[~here])-sr(a[~here]),4))
    # Delete the most influential individual Tuesdays, judged by absolute change to net profit.
    delta=(b-a).reshape(-1,12).sum(1)
    most=np.argsort(-abs(delta))
    print('baseline pooled scores',sr(a),sr(b))
    for k in (1,3,5,10,20):
        valid=np.ones(len(delta),bool)
        valid[most[:k]]=False
        print('exclude largest',k,sr(b.ravel()[valid.repeat(12)])-sr(a.ravel()[valid.repeat(12)]))
    def replay(r,q,expected,center):
        # Local sensitivity. Keep positions, future prices and dollar costs fixed. Only change
        # the first-bar payoff. Recalculate NAV at every step after modifying those payoffs.
        nav=START*np.cumprod(np.column_stack([np.ones(len(r)),1+r[:,:-1]]),axis=1)
        pnl=r*nav+(expected-center)*1e-4*q*mask*TONNES*P[index]
        return pnl/(START+np.cumsum(pnl,axis=1)-pnl)
    def lift(expected):
        return scores(replay(b,qb,expected,x.mean())).mean()-scores(replay(a,qa,expected,x.mean())).mean()
    print('assumed opening drift and mean advantage of waiting')
    for mu in [0.,x.mean(),-2.,-3.5,u.mean(),-5.,-7.]:
        print(round(mu,3),round(lift(mu),4))
    from scipy.optimize import brentq
    print('breakeven',brentq(lift,-15,15))
    # Estimate early-vs-late changes under prior-only grouping, no optimization.
    for eligible in [(year<=2023),(year>=2024)]:
        sub=(T&G&(hour==8))&eligible
        print('era',sum(sub),edge(R[sub]),edge(R.reshape(-1,12)[sub[::12],1:].mean(1)))
    # Equal-drift prior vs free first bar, trained only on earlier years.
    for side in (T&G,T&~G):
        results=[]
        for test in range(2022,2027):
            tr=side&(year<test)
            v=side&(year==test)&(hour==8)
            pred=np.array([0.,R[tr].mean(),R[tr&(hour==8)].mean()])
            results.append((R[v,None]-pred[None,:])**2)
        print('next-year open MSE zero, common, isolated',np.vstack(results).mean(0))


if __name__=='__main__':
    main()
