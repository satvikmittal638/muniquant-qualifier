"""Stress a failure of the Friday rule. Conditional scenarios, not forecasts."""
from friday import *


def trial():
    normal=candidates()['friday_overlay']
    rng=np.random.default_rng(914)
    scenarios=[]
    # Start across the post-change history with flat capital. Randomly reassign
    # Friday labels within each 170-day window, preserving the exact number of
    # longs. The historical price path and all non-Friday scores stay fixed.
    # Also test a complete inversion, even though it changes the long count.
    starts=np.repeat(np.arange(LATE,N-169),20)
    k=starts[:,None]+np.arange(170)
    fmask=fri[k]
    assert np.all(fmask.sum(axis=1)==34)
    labels=absent[k][fmask].reshape(-1,34)
    shuffle=rng.permuted(labels,axis=1)
    for name,labs in [('historical',labels),('half',np.where(rng.random(labels.shape)<.5,labels,shuffle)),
                      ('shuffled',shuffle),('opposite',~labels)]:
        policy=np.zeros_like(k,dtype=np.int8)
        policy[fmask]=np.where(labs,3,-1).ravel()
        pos=np.zeros(len(k))
        eq=pos+CAPITAL
        s1=pos.copy()
        s2=pos.copy()
        for j in range(SESSION):
            i=12*starts+j
            f=policy[:,j//12]
            u=np.where(f!=0,f,normal[i])
            want=np.where(abs(u-pos)>=.8,np.rint(u),pos) if j else pos
            assert np.max(abs(want-pos))<=5
            pnl=want*(cl[i]-op[i])*LOT-abs(want-pos)*op[i]*LOT*FEE
            if j==SESSION-1:
                pnl-=abs(want)*cl[i]*LOT*FEE
            pos=want
            r=pnl/eq
            eq+=pnl
            s1+=r
            s2+=r*r
        scaled=s1/np.sqrt(SESSION*(s2-s1*s1/SESSION)/(SESSION-1))
        net=eq/CAPITAL-1
        if name=='historical':
            known=pd.read_csv(OUT/'friday/rolling.csv')
            assert np.allclose(scaled,known.S2040.to_numpy()[starts])
        scenarios.append([name,*np.quantile(scaled,[.05,.5,.95]),np.mean(net<0),*np.quantile(net,[.05,.5,.95])])
    df=pd.DataFrame(scenarios,columns=['case','p05','median','p95','loss_fraction','low_net','median_net','high_net'])
    df.to_csv(OUT/'friday/decay.csv',index=False)
    print(df.round(4).to_string(index=False))

if __name__=='__main__':
    trial()
