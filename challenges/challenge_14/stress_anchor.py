"""Test a fixed long-run anchor, matched news paths and session starting conditions."""
from anchor import *
from audit import BASE, Y


def fixed():
    # Regress tomorrow's log change on today's log level through the end of 2023 only.
    train=D.date.dt.year.values<2024
    _,b,center=regression(logclose[train])
    f=b*(logclose[:-1]-np.log(center))
    print('Fixed, early center and slope',center,b)
    years=D.date.dt.year.values[1:]
    for test in [years>=2024,years==2024,years==2025,years==2026]:
        sq=dlog[test]**2
        err=(dlog[test]-f[test])**2
        skill=1-err.sum()/sq.sum()
        print('year, n, R2 vs no change',years[test][0],test.sum(),round(skill,6))
    # Compounded AM and PM returns. Boundary is 13:00.
    daily=C.reshape(-1,12)
    am=daily[:,4]/P[::12]-1
    pm=daily[:,-1]/daily[:,4]-1
    for ix in [(T&~G)[::12],(T&G)[::12]]:
        print('13:00 split',np.round([np.corrcoef(am[ix],pm[ix])[0,1],1e4*pm[ix&(am>0)].mean(),
                                   1e4*pm[ix&(am<=0)].mean()],4))
    # There should be no overnight gaps in historical execution prices.
    assert np.array_equal(P[1:],C[:-1])
    assert np.array_equal(D.open.values[1:],D.close.values[:-1])
    for k in lookbacks:
        for band in bands:
            q=ou(k,band)[::12]
            daily_net=q[k:]*dlog[k-1:]*1e4-2.5*abs(np.diff(q)[k-1:])
            daily_net[-1]-=2.5*abs(q[-1])
            expected=daily_net.sum()/np.linalg.norm(daily_net)
            assert np.isclose(expected,replay_null(logclose[None,:])[0,lookbacks.index(k)*3+bands.index(band)])


def news_null(n=5000):
    # Keep the news forecast fixed. Sign flip whole blocks of residual log changes.
    # BASE is a retrospective approximation in bp and includes the historical inventory break.
    known=BASE.reshape(-1,12).sum(1)[1:]*1e-4
    innovation=dlog-known
    reference=replay_null(logclose[None,:])[0]
    for block in (5,20):
        rng=np.random.default_rng(14140+block)
        simulated=[]
        for j in range(0,n,100):
            signs=rng.choice([-1.,1.],(min(n-j,100),int(np.ceil(len(dlog)/block))))
            x=known+innovation*np.repeat(signs,block,axis=1)[:,:len(dlog)]
            fake=np.pad(np.cumsum(x,axis=1),((0,0),(1,0)))
            simulated.append(replay_null(fake).max(axis=1))
        peaks=np.concatenate(simulated)
        print('news path fixed, days per block',block,'grid p 250 / 500',
              [(1+sum(peaks>=reference[k]))/(n+1) for k in (7,13)])


def starts():
    # Require 500 prior observations for every rule. Also test only flat warm-start regimes.
    frame=pd.read_csv(ROOT/'anchor_windows.csv')
    wide=frame.pivot(index='day',columns='name',values='sr170')
    d=wide.index.to_numpy()
    for win in (250,500):
        historical=ou(win)[::12]
        active=historical[d]!=0
        for tag,m in [('ready',d>=500),('flat',(d>=500)&~active),
                      ('disjoint',(d>=500)&np.isin(d,STARTS//12))]:
            for parent in (['actual','DP36'] if win==250 else ['DP36']):
                modified=('cap5' if parent=='actual' else parent)+' OU'+str(win)
                diff=(wide[modified]-wide[parent]).to_numpy()[m]
                print(win,tag,parent,'n, wins, same, mean change, median change',len(diff),
                      sum(diff>1e-10),sum(abs(diff)<1e-10),round(diff.mean(),4),round(np.median(diff),4))
        # Annualized-looking returns can be driven by just a few sustained excursions.
        q=historical[1:]
        net=q*dlog*1e4-2.5*abs(np.diff(q,prepend=0))
        net[-1]-=2.5*abs(q[-1])
        entry=(q!=0)&(q!=np.r_[0,q[:-1]])
        # Assign flattening fee to the trade it closes and split fees on direct flips.
        total=np.bincount(np.cumsum(entry),weights=net)[1:]
        flips=np.flatnonzero(q[1:]*q[:-1]<0)+1
        for i in flips:
            j=entry[:i+1].sum()-1
            total[j]+=2.5
            total[j-1]-=2.5
        print(win,'trades / winners / net log bp / top 3 share',len(total),sum(total>0),
              round(total.sum(),2),round(np.sort(total)[-3:].sum()/total.sum(),3))


if __name__=='__main__':
    fixed()
    starts()
    news_null()
